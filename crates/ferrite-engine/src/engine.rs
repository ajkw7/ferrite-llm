use std::sync::Arc;
use std::thread;
use std::time::Duration;

use ferrite_core::LlamaModel;
use ferrite_gguf::Tokenizer;
use ferrite_kv::PagedKvCache;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::metrics::MetricsRegistry;
use crate::sampler::SamplingParams;
use crate::scheduler::{EngineError, RequestId, Scheduler, SchedulerConfig, Sequence, StreamEvent};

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
        if matches!(ev, Some(StreamEvent::Done { .. } | StreamEvent::Error(_)) | None) {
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
}

impl InferenceEngine {
    pub fn spawn(
        model: LlamaModel,
        tokenizer: Tokenizer,
        kv_cache: PagedKvCache,
        scheduler_cfg: SchedulerConfig,
    ) -> Self {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<Command>();
        let metrics = Arc::new(MetricsRegistry::new());
        let metrics_bg = Arc::clone(&metrics);
        let tok_arc = Arc::new(tokenizer);
        let tok_bg = Arc::clone(&tok_arc);
        let model_name = model.config().model_name.clone();

        thread::Builder::new()
            .name("ferrite-scheduler".to_string())
            .spawn(move || {
                let mut scheduler = Scheduler::new(scheduler_cfg, kv_cache);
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
                        for seq in scheduler.running.drain(..) {
                            let _ = seq.tx.send(StreamEvent::Error(err.to_string()));
                        }
                    }
                }
            })
            .ok();

        Self {
            cmd_tx,
            metrics,
            tokenizer: tok_arc,
            model_name,
        }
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
        let id = format!("cmpl-{}", Uuid::new_v4().simple());
        let (tx, rx) = mpsc::unbounded_channel();
        let seq = Sequence::new(id.clone(), prompt_tokens, params, tx);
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
