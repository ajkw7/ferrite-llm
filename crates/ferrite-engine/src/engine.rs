use std::sync::Arc;
use std::thread;
use std::time::Duration;

use ferrite_core::LlamaModel;
use ferrite_gguf::Tokenizer;
use ferrite_kv::PagedKvCache;
use tokio::sync::{Semaphore, mpsc};
use uuid::Uuid;

use crate::draft::DraftModel;
use crate::metrics::MetricsRegistry;
use crate::sampler::SamplingParams;
use crate::scheduler::{
    EngineError, RequestId, Scheduler, SchedulerConfig, Sequence, StreamEvent, check_request_size,
};

enum Command {
    Submit(Box<Sequence>),
    Cancel(RequestId),
}

/// Handle for a submitted request. Automatically notifies the scheduler to cancel
/// and release KV-cache blocks when dropped (e.g., on SSE client disconnect).
pub struct RequestHandle {
    pub id: RequestId,
    pub rx: mpsc::UnboundedReceiver<StreamEvent>,
    cmd_tx: mpsc::UnboundedSender<Command>,
    completed: bool,
}

impl RequestHandle {
    pub async fn next_event(&mut self) -> Option<StreamEvent> {
        let ev = self.rx.recv().await;
        if matches!(
            ev,
            Some(StreamEvent::Done { .. } | StreamEvent::Error(_)) | None
        ) {
            self.completed = true;
        }
        ev
    }
}

impl Drop for RequestHandle {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.cmd_tx.send(Command::Cancel(self.id.clone()));
        }
    }
}

/// Thread-safe inference engine owning a dedicated continuous-batching scheduler thread.
#[derive(Clone)]
pub struct InferenceEngine {
    cmd_tx: mpsc::UnboundedSender<Command>,
    metrics: Arc<MetricsRegistry>,
    tokenizer: Arc<Tokenizer>,
    model_name: String,
    max_request_tokens: usize,
    max_num_seqs: usize,
    /// One permit per request that may be running or queued; `None` means no limit.
    queue_slots: Option<Arc<Semaphore>>,
}

impl InferenceEngine {
    pub fn spawn(
        model: LlamaModel,
        tokenizer: Tokenizer,
        kv_cache: PagedKvCache,
        scheduler_cfg: SchedulerConfig,
    ) -> Self {
        Self::spawn_with_draft(model, tokenizer, kv_cache, scheduler_cfg, None)
    }

    /// Like [`Self::spawn`], with speculative decoding if there is a draft model. Its vocabulary
    /// must have passed [`DraftModel::check_vocabulary`].
    pub fn spawn_with_draft(
        model: LlamaModel,
        tokenizer: Tokenizer,
        kv_cache: PagedKvCache,
        scheduler_cfg: SchedulerConfig,
        draft: Option<DraftModel>,
    ) -> Self {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<Command>();
        let metrics = Arc::new(MetricsRegistry::new());
        let metrics_bg = Arc::clone(&metrics);
        let tok_arc = Arc::new(tokenizer);
        let tok_bg = Arc::clone(&tok_arc);
        let max_num_seqs = scheduler_cfg.max_num_seqs;
        let model_name = model.config().model_name.clone();
        let max_request_tokens = model
            .config()
            .max_seq_len
            .min(kv_cache.config().total_token_slots());

        thread::Builder::new()
            .name("ferrite-scheduler".to_string())
            .spawn(move || {
                let mut scheduler = Scheduler::new(scheduler_cfg, kv_cache).with_draft(draft);
                loop {
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            Command::Submit(seq) => scheduler.add_request(*seq, &metrics_bg),
                            Command::Cancel(id) => scheduler.cancel_request(&id),
                        }
                    }

                    if !scheduler.has_pending() {
                        if cmd_rx.is_closed() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }

                    if let Err(err) = scheduler.step(&model, &tok_bg, &metrics_bg) {
                        tracing::error!("scheduler step error: {err}");
                        scheduler.fail_running(&err.to_string());
                    }
                }
            })
            .ok();

        Self {
            cmd_tx,
            metrics,
            tokenizer: tok_arc,
            model_name,
            max_request_tokens,
            max_num_seqs,
            queue_slots: None,
        }
    }

    /// Accept at most `max_queue` requests beyond the `max_num_seqs` that can run at once; further
    /// ones get [`EngineError::QueueFull`]. Call this before cloning the engine.
    pub fn with_queue_limit(mut self, max_queue: usize) -> Self {
        let permits = self
            .max_num_seqs
            .saturating_add(max_queue)
            .min(Semaphore::MAX_PERMITS);
        self.queue_slots = Some(Arc::new(Semaphore::new(permits)));
        self
    }

    /// Largest prompt plus `max_tokens` a request may use (context length or KV pool).
    pub fn max_request_tokens(&self) -> usize {
        self.max_request_tokens
    }

    /// False once the scheduler thread has exited, after which no request can complete.
    pub fn is_alive(&self) -> bool {
        !self.cmd_tx.is_closed()
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn metrics_prometheus(&self) -> String {
        self.metrics.render_prometheus()
    }

    pub fn submit(
        &self,
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
    ) -> Result<RequestHandle, EngineError> {
        check_request_size(
            prompt_tokens.len(),
            params.max_tokens,
            self.max_request_tokens,
        )?;
        let queue_slot = match &self.queue_slots {
            Some(slots) => Some(
                Arc::clone(slots)
                    .try_acquire_owned()
                    .map_err(|_| EngineError::QueueFull)?,
            ),
            None => None,
        };
        let id = format!("cmpl-{}", Uuid::new_v4().simple());
        let (tx, rx) = mpsc::unbounded_channel();
        let mut seq = Sequence::new(id.clone(), prompt_tokens, params, tx);
        seq.queue_slot = queue_slot;
        self.cmd_tx
            .send(Command::Submit(Box::new(seq)))
            .map_err(|_| EngineError::EngineClosed)?;
        Ok(RequestHandle {
            id,
            rx,
            cmd_tx: self.cmd_tx.clone(),
            completed: false,
        })
    }
}
