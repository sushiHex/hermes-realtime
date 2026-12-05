import { OutputStyleControls } from "./output-style";
import {
  ConnectionState,
  RemoteAudioTrack,
  Room,
  RoomEvent,
  Track,
  type LocalTrack,
  type RemoteParticipant,
  type RemoteTrack,
  type RemoteTrackPublication,
} from "livekit-client";
import { ConversationHistory } from "./conversation-history";

import {
  ApprovalDecisionController,
  AssistantGenerationAuthority,
  AssistantTurnAssembler,
  authorizeRemoteAudio,
  bootstrapRequestParameters,
  BoundedRetention,
  canCommitCredentialRefresh,
  canCommitMicrophoneVerification,
  ClientController,
  connectionPresentation,
  ConnectionAttempt,
  enforceMicrophoneMuteAuthority,
  ForegroundPollFailurePolicy,
  GenerationAuthority,
  formatSessionModelConfiguration,
  formatSessionTokenUsage,
  microphoneCaptureOptions,
  microphoneProcessingTelemetry,
  MicrophoneActivityGate,
  microphoneDeviceChoices,
  microphoneMuteSettlementIsCurrent,
  microphoneProcessingDisposition,
  MicrophoneReadinessAuthority,
  microphoneSignalLevel,
  naturalDuplexProfileEnabled,
  markdownEmphasisRuns,
  karaokeGapPendingStates,
  karaokeSegmentPendingStates,
  modelSelectionFor,
  reasoningEffortLabel,
  reboundCredential,
  rebindFailureAllowsFreshBootstrap,
  rebindRequestParameters,
  reloadOrBootstrap,
  reloadRebindIsSettled,
  rememberSession,
  rememberedSession,
  ResponseLatencyStatistics,
  RenderTimingTelemetry,
  formatLatencyDuration,
  ObjectiveLatencyTracker,
  parseSpeechTiming,
  partialTranscriptDisposition,
  provisionalSpeechYieldAllowed,
  ProvisionalSpeechYieldController,
  releaseRemoteAudio,
  releaseRemoteAudioBeforeRoomInvalidation,
  replaceRemoteAudio,
  remoteAudioTrackIsCurrent,
  SpeechKaraokeClock,
  SpeechMediaStartRegistry,
  SpeechYieldController,
  SpeechTimingRegistry,
  SerializedAsyncQueue,
  settleMediaActivation,
  settleMicrophoneMuteChoice,
  settleMicrophoneVerification,
  settleReconnectedMicrophone,
  sameSpeechAuthority,
  sessionTogglePresentation,
  takeOptionalBootstrapCapability,
  terminalDisconnectIsAuthoritative,
  taskStatusPresentation,
  UserTurnAssembler,
  userTranscriptProjectionDisposition,
  type ApprovalDecision,
  type MarkdownEmphasisRun,
  type MicrophoneProcessingTelemetry,
  type RenderTimingRecord,
  type SpeechTiming,
  type UserTranscriptProjectionSource,
  type VoicePathState,
} from "./controller";
import {
  EvidenceControlTimeoutError,
  mountEvidenceControls,
} from "./evidence-controls";
import { mountSearchEgressControls } from "./search-egress-controls";
import {
  connectionFailureCategory,
  ConnectionRequestRejected,
  renderConnectionRecovery,
  type ConnectionFailure,
  type ConnectionFailureStage,
} from "./connection-recovery";
import { mountTypedComposerEnterSubmission } from "./typed-composer";
import { mountTaskCancelControl } from "./task-controls";
import { VoiceDeleteControls } from "./voice-delete-controls";
import { PlaybackOutputGate, PlaybackVolumeControls } from "./playback-volume";
import {
  audioContextStateName,
  ReceiveStatsSampler,
  type ReceiveStatsContext,
  type ReceiveStatsSample,
} from "./receive-stats";
import { TaskProposalControls } from "./task-proposals";
import {
  parseBootstrapCredential,
  parseCaptureStatus,
  parseEventBatch,
  parseModelCatalog,
  parseSearchEgressStatus,
  parseSessionModelConfiguration,
  parseSessionTokenUsage,
  parseSpeechAuthority,
  parseSpeechRuntime,
  parseVoiceConfiguration,
  type BootstrapCredential,
  type ModelCatalog,
  type PublicEvent,
  type SpeechAuthority,
} from "./protocol";
import {
  fetchLocalModelRequest,
  LOCAL_MODEL_METADATA_TIMEOUT_MS,
  LOCAL_MODEL_PREPARATION_TIMEOUT_MS,
  localModelPreparationFor,
  LocalModelProtocolError,
  parseLocalModelCatalog,
  parseLocalModelPreparation,
  type LocalModelCatalog,
  type PreparedLocalModelSelection,
} from "./local-model-selection";

class RequiredEventsProtocolRefused extends Error {}

function element<T extends HTMLElement>(id: string): T {
  const value = document.getElementById(id);
  if (!(value instanceof HTMLElement)) {
    throw new Error(`Required client element is missing: ${id}`);
  }
  return value as T;
}

const stateOutput = element<HTMLOutputElement>("connection-state");
const connectionStatus = element<HTMLDivElement>("connection-status");
const microphoneActivity = element<HTMLButtonElement>("microphone-activity");
const microphoneActivityLabel = element<HTMLSpanElement>("microphone-activity-label");
const microphoneLevel = element<HTMLElement>("microphone-level");
const sessionToggleButton = element<HTMLButtonElement>("session-toggle");
const connectionRecovery = element<HTMLOutputElement>("connection-recovery");
const stopSpeakingButton = element<HTMLButtonElement>("stop-speaking");
const deleteVoiceButton = element<HTMLButtonElement>("delete-voice-conversation");
const voiceDeleteStatus = element<HTMLOutputElement>("voice-delete-status");
const speechRendererState = element<HTMLOutputElement>("speech-renderer-state");
const muteButton = microphoneActivity;
const microphoneSelect = element<HTMLSelectElement>("microphone");
const outputStyleControls = new OutputStyleControls(
  element<HTMLSelectElement>("output-style"),
  element<HTMLOutputElement>("output-style-status"),
  () => window.localStorage,
);
const voiceSelect = element<HTMLSelectElement>("voice");
const voiceControl = voiceSelect.closest<HTMLLabelElement>("label");
const modelSelect = element<HTMLSelectElement>("model-select");
const effortSelect = element<HTMLSelectElement>("effort-select");
const modelSelectionState = element<HTMLParagraphElement>("model-selection-state");
const localModelPicker = element<HTMLDivElement>("local-model-picker");
const existingModelControls = document.querySelector<HTMLElement>(".model-controls");
const localModelOptions = element<HTMLFieldSetElement>("local-model-options");
const localModelSelect = element<HTMLSelectElement>("local-model-select");
const localModelContextInput = element<HTMLInputElement>("local-model-context-input");
const localModelBudgetNote = element<HTMLParagraphElement>("local-model-budget-note");
const localModelAdvertised = element<HTMLElement>("local-model-advertised");
const localModelRequested = element<HTMLElement>("local-model-requested");
const localModelEffective = element<HTMLElement>("local-model-effective");
const localModelSelectionState = element<HTMLOutputElement>("local-model-selection-state");
const localModelRetry = element<HTMLButtonElement>("local-model-retry");
const localModelChange = element<HTMLButtonElement>("local-model-change");
const typedForm = element<HTMLFormElement>("typed-form");
const typedInput = element<HTMLTextAreaElement>("typed-input");
const sendButton = element<HTMLButtonElement>("send");
const transcript = element<HTMLOListElement>("transcript");
const conversationHistory = new ConversationHistory(transcript.parentElement!);
const transcriptEmpty = element<HTMLDivElement>("transcript-empty");
const readinessHeadline = element<HTMLHeadingElement>("readiness-headline");
const readinessDetail = element<HTMLParagraphElement>("readiness-detail");
const markers = element<HTMLOListElement>("markers");
const remoteAudio = element<HTMLAudioElement>("remote-audio");
mountTypedComposerEnterSubmission(typedInput, typedForm, sendButton);
const evidenceControls = mountEvidenceControls(document, {
  submit: submitEvidenceControl,
});
evidenceControls.setInteractive(false);
const searchEgressControls = mountSearchEgressControls(document, {
  submit: submitSearchEgressControl,
});
searchEgressControls.setInteractive(false);
const modelFields = [
  element<HTMLElement>("model-provider"),
  element<HTMLElement>("model-name"),
  element<HTMLElement>("model-access"),
  element<HTMLElement>("model-effort"),
  element<HTMLElement>("model-transport"),
  element<HTMLElement>("model-context"),
  element<HTMLElement>("model-usage-reporting"),
  element<HTMLElement>("model-requested-context"),
  element<HTMLElement>("model-advertised-context"),
  element<HTMLElement>("model-effective-context"),
] as const;
const speechFields = [
  element<HTMLElement>("stt-provider"),
  element<HTMLElement>("stt-model"),
  element<HTMLElement>("tts-provider"),
  element<HTMLElement>("tts-model"),
] as const;
const usageFields = [
  element<HTMLElement>("usage-total"),
  element<HTMLElement>("usage-input"),
  element<HTMLElement>("usage-cached"),
  element<HTMLElement>("usage-output"),
  element<HTMLElement>("usage-reasoning"),
] as const;
const latencyLast = element<HTMLElement>("latency-last");
const latencyAverage = element<HTMLElement>("latency-average");
const knowledgeRoute = element<HTMLElement>("knowledge-route");
const knowledgeLatencyFields = [
  element<HTMLElement>("knowledge-last"),
  element<HTMLElement>("knowledge-p50"),
  element<HTMLElement>("knowledge-p95"),
] as const;
const transcriptRetention = new BoundedRetention<HTMLLIElement>(128, 131_072);
const markerRetention = new BoundedRetention<HTMLLIElement>(256, 32_768);
const eventPollIntervalMs = 100;
const voicePathReadinessTimeoutMs = 8_000;
const provisionalSpeechYieldTimeoutMs = 10_000;
const provisionalSpeechQuietReleaseMs = 750;
const provisionalSpeechVolume = 0.18;

class MicrophoneSignalMonitor {
  private context: AudioContext | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private animationFrame: number | null = null;
  private active: boolean | null = null;
  private muted = false;
  private readonly gate = new MicrophoneActivityGate();
  private readonly samples = new Float32Array(256);

  prepare(): void {
    if (this.context !== null) return;
    this.context = new AudioContext({ latencyHint: "interactive" });
    void this.context.resume().catch(() => addMarker("microphone_meter_resume_blocked"));
  }

  attach(track: MediaStreamTrack): void {
    this.detachSource();
    this.prepare();
    const context = this.context;
    if (context === null) throw new Error("microphone signal context is unavailable");
    const analyser = context.createAnalyser();
    analyser.fftSize = this.samples.length;
    analyser.smoothingTimeConstant = 0;
    const source = context.createMediaStreamSource(new MediaStream([track]));
    source.connect(analyser);
    this.source = source;
    this.analyser = analyser;
    microphoneActivity.dataset.enabled = "true";
    this.active = null;
    this.setActive(false);
    this.sample();
  }

  stop(): void {
    this.detachSource();
    const context = this.context;
    this.context = null;
    if (context !== null) void context.close().catch(() => undefined);
    microphoneActivity.dataset.enabled = "false";
    this.active = null;
    this.setActive(false, "Mic off");
    microphoneLevel.style.transform = "scaleX(0)";
    this.gate.reset();
  }

  setMuted(muted: boolean): void {
    if (this.muted !== muted) this.active = null;
    this.muted = muted;
    if (muted) {
      this.setActive(false, "Mic muted");
      microphoneLevel.style.transform = "scaleX(0)";
    }
  }

  get isActive(): boolean {
    return this.active === true;
  }

  private detachSource(): void {
    if (this.animationFrame !== null) cancelAnimationFrame(this.animationFrame);
    this.animationFrame = null;
    this.source?.disconnect();
    this.analyser?.disconnect();
    this.source = null;
    this.analyser = null;
    this.gate.reset();
  }

  private setActive(
    active: boolean,
    label = active ? "Mic active" : "Mic on",
    observedAt = performance.now(),
  ): void {
    if (this.active === active) return;
    const wasInactive = this.active === false;
    this.active = active;
    microphoneActivity.dataset.active = String(active);
    microphoneActivityLabel.textContent = label;
    if (active && wasInactive) beginProvisionalSpeechYield(observedAt);
    if (!active) quietProvisionalSpeechYield();
  }

  private sample = (): void => {
    const analyser = this.analyser;
    if (analyser === null) return;
    if (this.muted) {
      this.setActive(false, "Mic muted");
      microphoneLevel.style.transform = "scaleX(0)";
      this.animationFrame = requestAnimationFrame(this.sample);
      return;
    }
    analyser.getFloatTimeDomainData(this.samples);
    const level = microphoneSignalLevel(this.samples);
    const observedAt = performance.now();
    const active = this.gate.observe(level, observedAt);
    this.setActive(active, undefined, observedAt);
    microphoneLevel.style.transform = `scaleX(${Math.min(1, level / 0.12).toFixed(3)})`;
    this.animationFrame = requestAnimationFrame(this.sample);
  };
}

const controller = new ClientController();
const microphoneSignalMonitor = new MicrophoneSignalMonitor();

function prepareMicrophoneSignalMonitor(): void {
  try {
    microphoneSignalMonitor.prepare();
  } catch {
    addMarker("microphone_meter_unavailable");
  }
}

function attachMicrophoneSignalMonitor(track: LocalTrack): void {
  try {
    microphoneSignalMonitor.attach(track.mediaStreamTrack);
    addMarker("microphone_meter_attached");
  } catch {
    microphoneSignalMonitor.stop();
    addMarker("microphone_meter_unavailable");
  }
}

const objectiveLatency = new ObjectiveLatencyTracker();
const responseLatency = new ResponseLatencyStatistics();
let capability: string | null = null;
let stableLaunch = false;
let credential: BootstrapCredential | null = null;
// One bounded public identity/request record owns recovery in this page.
// Browser persistence is optional; the existing parser validates its initial value.
const initiallyRememberedSession = rememberedSession(tabStorage());
let sessionRecord = initiallyRememberedSession === null
  ? null : JSON.stringify(initiallyRememberedSession);
const sessionRecoveryStorage = {
  getItem: () => sessionRecord,
  setItem: (key: string, value: string): void => {
    sessionRecord = value;
    tabStorage()?.setItem(key, value);
  },
  removeItem: (key: string): void => {
    sessionRecord = null;
    tabStorage()?.removeItem(key);
  },
};
let pendingRebindRequestId: string | null = null;
let projectionResyncAttempted = false;
let remoteStopRequired = false;
let connectionFailure: ConnectionFailure | null = null;
let sessionStopVersion = 0;
let room: Room | null = null;
const admittedRooms = new WeakSet<Room>();
let inputSequence = 0;
let eventSequence = 0;
let microphoneProcessingEvidence: {
  readonly track: LocalTrack;
  readonly value: MicrophoneProcessingTelemetry;
} | null = null;
let operation: AbortController | null = null;
let connectionAttempt: ConnectionAttempt<Room> | null = null;
let eventPolling: AbortController | null = null;
let credentialRefreshTimer: number | null = null;
let selectedVoice: string | null = null;
let selectableModels: ModelCatalog | null = null;
let modelSelectionPending = false;
let localModelCatalog: LocalModelCatalog | null = null;
let localModelPrevious: LocalModelCatalog | null = null;
let localModelReplacementUnconfirmed = false;
let localModelDiscoveryState: "loading" | "ready" | "disabled" | "error" = "loading";
let localModelDiscoveryPending = false;
let localModelPreparationPending = false;
let localModelPreparationError: string | null = null;
let localModelDiscoveryError: string | null = null;
let localModelDiscoveryGeneration = 0;
let localModelDiscoveryAbort: AbortController | null = null;
let microphoneReady: boolean | null = null;
let voicePathState: VoicePathState = "waiting";
let voicePathReadinessTimer: number | null = null;
let microphoneVerificationGeneration = 0;
let mediaIncarnation = 0;
let activeMicrophoneTrack: LocalTrack | null = null;
let userMicrophoneMuted = false;
let microphoneMutePending = false;
const microphoneReadinessAuthority = new MicrophoneReadinessAuthority<Room, LocalTrack>();
const reconnectMicrophoneQueue = new SerializedAsyncQueue();
const audioDiagnosticQueue = new SerializedAsyncQueue();
let roomStartedAt: number | null = null;
const receiveStatsSampler = new ReceiveStatsSampler({
  readStats: async () => {
    const track = activeRemoteTrack;
    return track === null ? undefined : await track.getRTCStatsReport();
  },
  submit: submitReceiveStatsSample,
  now: () => performance.now(),
  delay: (ms) => new Promise<void>((resolve) => window.setTimeout(resolve, ms)),
});
const typedSubmissionQueue = new SerializedAsyncQueue();
const maxTypedSubmissions = 8;
let typedSubmissionCount = 0;
let typedSubmissionGeneration: object = Object.freeze({});
let activeTypedSubmission: {
  readonly abort: AbortController;
  readonly participantIdentity: string;
} | null = null;
const microphoneEnumerationAuthority = new GenerationAuthority();
const lifecycleAuthority = new GenerationAuthority();
const eventPollFailurePolicy = new ForegroundPollFailurePolicy(5);
const localMediaReleaseTimeoutMs = 1_000;
const stopRequestTimeoutMs = 5_000;
const connectionRequestTimeoutMs = 10_000;
const approvalController = new ApprovalDecisionController(
  async (sequence, approvalId, decision) => {
    const activeCredential = credential;
    const view = approvalCardViews.get(approvalId);
    if (view === undefined || !approvalCardHasAuthority(view) ||
      view.pendingDecision?.participantIdentity !== activeCredential?.participantIdentity) {
      try {
        throw new Error("approval connection authority is unavailable");
      } finally {
        console.info(`[approval-decision-refused] ${JSON.stringify({ count: 1, category: "connection_changed" })}`);
      }
    }
    try {
      const response = await fetch("/api/v1/approval", {
        method: "POST",
        headers: {
          ...authorization(activeCredential!.token),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ approvalId, decision, sequence }),
        cache: "no-store",
        credentials: "omit",
        referrerPolicy: "no-referrer",
      });
      if (!response.ok) throw new Error("approval decision rejected");
    } catch (error) {
      // The server may have acted before the response was lost. A replacement
      // participant owns a different input lease and must survive an old failure.
      if (credential?.participantIdentity === activeCredential!.participantIdentity) {
        try {
          retireUncertainInputCredential();
          await disconnectLocal();
        } finally {
          console.info(`[approval-decision-refused] ${JSON.stringify({ count: 1, category: "acknowledgment_uncertain" })}`);
        }
      }
      throw error;
    }
  },
);
const launchStarted = performance.now();

function appendBounded(
  target: HTMLOListElement,
  item: HTMLLIElement,
  retention: BoundedRetention<HTMLLIElement>,
): void {
  target.append(item);
  for (const obsolete of retention.admit(item, retainedDomCost(item))) {
    obsolete.remove();
  }
}

function retainedDomCost(item: HTMLLIElement): number {
  return (item.textContent?.length ?? 0) + item.querySelectorAll("*").length * 32;
}

function syncTranscriptEmptyState(): void {
  transcriptEmpty.hidden = transcript.childElementCount > 0;
}

function addMarker(name: string, started = launchStarted): void {
  const item = document.createElement("li");
  item.textContent = `${name}: ${(performance.now() - started).toFixed(1)} ms`;
  appendBounded(markers, item, markerRetention);
}

function addTranscript(
  role: "You" | "Assistant",
  text: string,
  interrupted = false,
): void {
  const dataRole = role === "You" ? "user" : "assistant";
  if (dataRole === "assistant") {
    closeActiveUserTurn();
    pendingTaskAnchors.clear();
  }
  if (partialTranscriptRole === dataRole) {
    clearPartialTranscript();
  }

  const item = document.createElement("li");
  item.dataset.role = dataRole;
  if (interrupted) item.dataset.interrupted = "true";
  const label = document.createElement("strong");
  label.textContent = `${role}${interrupted ? " (interrupted)" : ""}: `;
  item.append(label, document.createTextNode(text));
  appendTranscriptBounded(item);
  syncTranscriptEmptyState();
  conversationHistory.follow();
}

function projectTaskResult(event: PublicEvent): void {
  const { taskId, text } = event.data;
  if (typeof taskId !== "string" || typeof text !== "string" || !text.trim()) return;
  projectTaskStateCard(event);
  const view = taskCardViews.get(taskId);
  if (view === undefined) return;
  if (view.result === null) {
    const disclosure = document.createElement("details");
    disclosure.className = "task-result";
    const summary = document.createElement("summary");
    summary.textContent = "Task result";
    const content = document.createElement("p");
    content.className = "operation-detail";
    disclosure.append(summary, content);
    view.item.append(disclosure);
    view.result = content;
    disclosure.addEventListener("toggle", () => conversationHistory.refresh());
  }
  view.result.textContent = text;
  refreshOperationCard(view.item);
}

interface TaskCardView {
  readonly item: HTMLLIElement;
  readonly status: HTMLParagraphElement;
  readonly controls: HTMLDivElement;
  readonly feedback: HTMLParagraphElement;
  readonly cancellation: ReturnType<typeof mountTaskCancelControl>;
  participantIdentity: string | null;
  readonly startedBrowserMs: number;
  readonly startedServerMs: number;
  currentStatus: string;
  timer: number | null;
  result: HTMLParagraphElement | null;
}

interface ApprovalCardView {
  readonly item: HTMLLIElement;
  readonly status: HTMLParagraphElement;
  readonly approve: HTMLButtonElement;
  readonly reject: HTMLButtonElement;
  actionable: boolean;
  participantIdentity: string | null;
  pendingDecision: { readonly participantIdentity: string } | null;
}

const taskCardViews = new Map<string, TaskCardView>();
// A new task card waiting for the assistant turn whose acknowledgement announces it
// (#500). The server accepts the task before that turn speaks, so the turn is placed
// above the card when it first appears. Any other assistant turn ends every wait, so
// a card never moves across unrelated history; each live card holds at most one entry.
const pendingTaskAnchors = new Map<string, HTMLLIElement>();

function forgetTaskAnchor(item: HTMLLIElement): void {
  for (const [turnId, card] of pendingTaskAnchors) {
    if (card === item) pendingTaskAnchors.delete(turnId);
  }
}
// Concurrent background runs can each hold a pending approval, and the server
// retains and resolves them by exact id in any order. Every actionable request
// therefore needs its own card; a single active reference stranded the older run
// until the whole session was stopped.
const approvalCardViews = new Map<string, ApprovalCardView>();
const taskProposalControls = new TaskProposalControls(document, {
  credential: () => credential,
  connected: () => controller.state === "connected",
  submit: async (token, body) => {
    const response = await fetch("/api/v1/task-proposal-decision", {
      method: "POST", headers: {...authorization(token), "Content-Type":"application/json"},
      body: JSON.stringify(body), cache:"no-store", credentials:"omit", referrerPolicy:"no-referrer",
    });
    if (!response.ok) throw new Error("task proposal decision rejected");
    return response.json();
  },
  admit: admitOperationCard,
  changed: updateTranscriptBounded,
});

function actionableOperationCard(item: HTMLLIElement): boolean {
  if (taskProposalControls.actionable(item)) return true;
  for (const view of approvalCardViews.values()) {
    if (view.item === item && view.actionable) return true;
  }
  return false;
}

function forgetEvictedOperationCard(item: HTMLLIElement): void {
  forgetTaskAnchor(item);
  taskProposalControls.forget(item);
  const approvalId = item.dataset.approvalId;
  if (approvalId !== undefined && approvalCardViews.get(approvalId)?.item === item) {
    approvalCardViews.delete(approvalId);
  }
  const taskId = item.dataset.taskId;
  if (taskId === undefined) return;
  const view = taskCardViews.get(taskId);
  if (view?.item === item) {
    if (view.timer !== null) window.clearInterval(view.timer);
    view.cancellation.dispose();
    conversationHistory.forget(item);
    taskCardViews.delete(taskId);
  }
}

function disposeTranscriptEvictions(obsoleteItems: readonly HTMLLIElement[]): void {
  const pending = [...obsoleteItems];
  const repinned = new Set<HTMLLIElement>();
  while (pending.length > 0) {
    const obsolete = pending.shift();
    if (obsolete === undefined) break;
    if (actionableOperationCard(obsolete) && !repinned.has(obsolete)) {
      repinned.add(obsolete);
      transcript.append(obsolete);
      pending.push(...transcriptRetention.admit(obsolete, retainedDomCost(obsolete)));
      continue;
    }
    forgetEvictedOperationCard(obsolete);
    obsolete.remove();
  }
}

function appendTranscriptBounded(item: HTMLLIElement, before: HTMLLIElement | null = null): void {
  if (before !== null && before.parentElement === transcript) transcript.insertBefore(item, before);
  else transcript.append(item);
  if (conversationHistory.isActive(item)) return;
  disposeTranscriptEvictions(transcriptRetention.admit(item, retainedDomCost(item)));
}

function updateTranscriptBounded(item: HTMLLIElement): boolean {
  if (!item.isConnected) return false;
  if (conversationHistory.isActive(item)) return true;
  disposeTranscriptEvictions(transcriptRetention.update(item, retainedDomCost(item)));
  return item.isConnected;
}

function admitOperationCard(item: HTMLLIElement): void {
  closeActiveUserTurn();
  appendTranscriptBounded(item);
  syncTranscriptEmptyState();
  conversationHistory.follow();
}

function refreshOperationCard(item: HTMLLIElement): void {
  if (updateTranscriptBounded(item)) conversationHistory.follow();
}

function projectTaskStateCard(event: PublicEvent): void {
  const data = event.data;
  const taskId = data.taskId;
  const status = data.status;
  if ((status === "rejected" || status === "uncertain") && taskId === null) {
    const knownReasons = new Set([
      "Task command acknowledgment is uncertain. Check task status before trying again.",
      "Task control is unavailable until the host restarts.",
      "invalid explicit task command",
    ]);
    const notice = document.createElement("li");
    notice.dataset.role = "operation";
    notice.dataset.operation = "task-command";
    notice.setAttribute("role", "status");
    notice.textContent = typeof data.reason === "string" && knownReasons.has(data.reason)
      ? data.reason : "Task command was refused.";
    admitOperationCard(notice);
    return;
  }
  if (
    typeof taskId !== "string" ||
    !/^task_[A-Za-z0-9][A-Za-z0-9_.:-]{0,122}$/.test(taskId) ||
    typeof status !== "string" ||
    !new Set(["active", "cancelling", "completed", "failed", "interrupted", "rejected"]).has(
      status,
    )
  ) {
    return;
  }
  let view = taskCardViews.get(taskId);
  // A cancellation refusal is command feedback, not a new task lifecycle.
  if (status === "rejected" && view !== undefined) {
    view.feedback.textContent = "Cancellation was refused. The task status has not changed.";
    refreshOperationCard(view.item);
    return;
  }
  const live = status === "active" || status === "cancelling";
  if (live && (view === undefined || !conversationHistory.isActive(view.item))) {
    const activeCount = [...taskCardViews.values()].filter((card) =>
      conversationHistory.isActive(card.item),
    ).length;
    if (activeCount >= 256) {
      try {
        let notice = document.querySelector<HTMLElement>(".history-capacity-notice");
        if (notice === null) {
          notice = document.createElement("span");
          notice.className = "history-capacity-notice";
          notice.setAttribute("role", "status");
          typedForm.prepend(notice);
        }
        notice.textContent = "Some active tasks could not be displayed. Reload the page to refresh task state.";
        return;
      } finally {
        console.info(`[history-capacity] ${JSON.stringify({ activeCount, limit: 256, category: "active_task_capacity" })}`);
      }
    }
  }

  if (view === undefined || !view.item.isConnected) {
    const item = document.createElement("li");
    item.dataset.role = "operation";
    item.dataset.operation = "task";
    item.dataset.taskId = taskId;
    const row = document.createElement("div");
    row.className = "task-card-row";
    const label = document.createElement("strong");
    label.className = "task-card-label";
    label.textContent = "Background task";
    const state = document.createElement("p");
    state.className = "task-card-status";
    state.setAttribute("role", "timer");
    const controls = document.createElement("div");
    controls.className = "task-card-controls";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "button danger";
    cancel.textContent = "Cancel";
    const feedback = document.createElement("p");
    feedback.className = "operation-detail";
    feedback.setAttribute("role", "status");
    controls.append(cancel);
    row.append(label, state, controls);
    item.append(row, feedback);
    const cancellation = mountTaskCancelControl(cancel, {
      taskId,
      canCancel: () => controller.state === "connected" &&
        view?.currentStatus === "active" &&
        view.participantIdentity === credential?.participantIdentity,
      submit: submitTyped,
      onFailure: () => {
        feedback.textContent = "Cancellation was not confirmed. Check task status.";
        refreshOperationCard(item);
      },
    });
    view = {
      item,
      status: state,
      controls,
      feedback,
      cancellation,
      participantIdentity: credential?.participantIdentity ?? null,
      startedBrowserMs: performance.now(),
      startedServerMs: event.monotonicMs,
      currentStatus: status,
      timer: null,
      result: null,
    };
    taskCardViews.set(taskId, view);
    conversationHistory.setActive(item, live);
    admitOperationCard(item);
    const anchor = data.anchorTurnId;
    if (
      typeof anchor === "string" &&
      assistantTurns.get(anchor)?.item.isConnected !== true &&
      !pendingTaskAnchors.has(anchor)
    ) {
      pendingTaskAnchors.set(anchor, item);
    }
  }
  if (!live) forgetTaskAnchor(view.item);
  const wasLive = conversationHistory.isActive(view.item);
  conversationHistory.setActive(view.item, live);
  if (live) transcriptRetention.remove(view.item);
  else if (wasLive) {
    disposeTranscriptEvictions(transcriptRetention.admit(view.item, retainedDomCost(view.item)));
  }
  view.item.dataset.status = status;
  view.currentStatus = status;
  view.participantIdentity = credential?.participantIdentity ?? null;
  view.controls.hidden = status !== "active";
  view.feedback.textContent = "";
  view.cancellation.refresh();
  const render = (): void => {
    const elapsedMs =
      view!.currentStatus === "active" || view!.currentStatus === "cancelling"
        ? performance.now() - view!.startedBrowserMs
        : Math.max(0, event.monotonicMs - view!.startedServerMs);
    view!.status.textContent = taskStatusPresentation(view!.currentStatus, elapsedMs);
  };
  render();
  if (status === "active" || status === "cancelling") {
    if (view.timer === null) view.timer = window.setInterval(render, 1_000);
  } else if (view.timer !== null) {
    window.clearInterval(view.timer);
    view.timer = null;
  }
  refreshOperationCard(view.item);
}

function projectApprovalCard(data: PublicEvent["data"]): void {
  const approvalId = data.approvalId;
  const state = data.state;
  const actionable = data.actionable === true;
  if (typeof approvalId !== "string" || typeof state !== "string") return;

  if (!actionable) {
    const view = approvalCardViews.get(approvalId);
    if (view === undefined) return;
    view.actionable = false;
    view.pendingDecision = null;
    view.approve.disabled = true;
    view.reject.disabled = true;
    view.item.dataset.status = state;
    view.status.textContent = state === "approve" ? "Approved." : state === "reject" ? "Rejected." : state;
    updateTranscriptBounded(view.item);
    return;
  }

  const command = data.command;
  const description = data.description;
  const taskId = data.taskId;
  if (
    typeof command !== "string" ||
    command.trim().length < 1 ||
    typeof description !== "string" ||
    description.trim().length < 1 ||
    typeof taskId !== "string"
  ) {
    return;
  }

  const existing = approvalCardViews.get(approvalId);
  if (existing !== undefined && existing.item.isConnected) {
    if (!approvalController.isSubmittingApproval(approvalId)) existing.pendingDecision = null;
    existing.actionable = true;
    existing.participantIdentity = credential?.participantIdentity ?? null;
    existing.item.dataset.status = state;
    renderApprovalCardAuthority(existing);
    return;
  }

  const item = document.createElement("li");
  item.dataset.role = "operation";
  item.dataset.operation = "approval";
  item.dataset.approvalId = approvalId;
  item.dataset.status = state;
  const label = document.createElement("strong");
  label.textContent = "Approval required";
  const title = document.createElement("span");
  title.className = "operation-title";
  title.textContent = description;
  const status = document.createElement("p");
  status.className = "operation-detail";
  status.textContent = "Review the requested command before continuing.";
  const commandView = document.createElement("code");
  commandView.className = "operation-command";
  commandView.textContent = command;
  const meta = document.createElement("span");
  meta.className = "operation-meta";
  meta.textContent = taskId;
  const controls = document.createElement("div");
  controls.className = "approval-controls";
  const approve = document.createElement("button");
  approve.className = "button approve";
  approve.type = "button";
  approve.textContent = "Approve";
  const reject = document.createElement("button");
  reject.className = "button secondary";
  reject.type = "button";
  reject.textContent = "Reject";
  controls.append(approve, reject);
  item.append(label, title, status, commandView, meta, controls);
  const view: ApprovalCardView = {
    item, status, approve, reject, actionable: true,
    participantIdentity: credential?.participantIdentity ?? null, pendingDecision: null,
  };
  approvalCardViews.set(approvalId, view);
  // Disable this card's controls for the whole round trip. Without this a
  // double-click, or Approve immediately followed by Reject, issues two
  // decisions for the same request. Other pending approvals stay actionable.
  const submitDecision = (decision: "approve" | "reject"): void => {
    if (approve.disabled || reject.disabled) return;
    approve.disabled = true;
    reject.disabled = true;
    void submitApproval(approvalId, decision).catch(() => {
      addMarker("approval_failed");
    });
  };
  approve.addEventListener("click", () => submitDecision("approve"));
  reject.addEventListener("click", () => submitDecision("reject"));
  renderApprovalCardAuthority(view);
  admitOperationCard(item);
}

function approvalCardHasAuthority(view: ApprovalCardView): boolean {
  return view.actionable && controller.state === "connected" &&
    view.participantIdentity === credential?.participantIdentity;
}

function renderApprovalCardAuthority(view: ApprovalCardView): void {
  const enabled = approvalCardHasAuthority(view) && view.pendingDecision === null;
  view.approve.disabled = !enabled;
  view.reject.disabled = !enabled;
  if (view.actionable) {
    view.status.textContent = !approvalCardHasAuthority(view)
      ? "Reconnect to review this approval."
      : view.pendingDecision !== null ? "Submitting decision…"
      : "Review the requested command before continuing.";
  }
}

let partialTranscriptItem: HTMLLIElement | null = null;
let partialTranscriptRole: "user" | "assistant" | null = null;
let partialTranscriptText = "";

interface UserTurnView {
  readonly assembler: UserTurnAssembler;
  readonly item: HTMLLIElement;
  readonly content: Text;
}

let activeUserTurn: UserTurnView | null = null;

function closeActiveUserTurn(): void {
  activeUserTurn?.assembler.close();
  activeUserTurn = null;
}

function addUserTranscript(text: string): void {
  if (partialTranscriptRole === "user") clearPartialTranscript();
  if (activeUserTurn === null || !activeUserTurn.item.isConnected) {
    const item = document.createElement("li");
    item.dataset.role = "user";
    const label = document.createElement("strong");
    label.textContent = "You: ";
    const content = document.createTextNode("");
    item.append(label, content);
    appendTranscriptBounded(item);
    activeUserTurn = { assembler: new UserTurnAssembler(), item, content };
    syncTranscriptEmptyState();
  }
  const view = activeUserTurn;
  const snapshot = view.assembler.admit(text);
  view.content.data = snapshot.text;
  updateTranscriptBounded(view.item);
  if (!view.item.isConnected) activeUserTurn = null;
  syncTranscriptEmptyState();
  conversationHistory.follow();
}

function projectUserTranscript(source: UserTranscriptProjectionSource, text: string): void {
  if (userTranscriptProjectionDisposition(source) === "project") {
    addUserTranscript(text);
  }
}

function clearPartialTranscript(): void {
  partialTranscriptItem?.remove();
  partialTranscriptItem = null;
  partialTranscriptRole = null;
  partialTranscriptText = "";
  syncTranscriptEmptyState();
}

function retainInterruptedAssistantTranscript(): void {
  if (partialTranscriptRole !== "assistant" || !partialTranscriptText.trim()) {
    clearPartialTranscript();
    return;
  }
  const text = partialTranscriptText;
  clearPartialTranscript();
  addTranscript("Assistant", text, true);
}

function updatePartialTranscript(role: "user" | "assistant", text: string): void {
  if (role === "assistant") closeActiveUserTurn();
  if (partialTranscriptItem !== null && partialTranscriptRole !== role) {
    clearPartialTranscript();
  }
  if (partialTranscriptItem === null) {
    partialTranscriptItem = document.createElement("li");
    partialTranscriptItem.dataset.partialTranscript = "true";
    partialTranscriptItem.dataset.role = role;
    partialTranscriptRole = role;
    transcript.append(partialTranscriptItem);
    syncTranscriptEmptyState();
  }
  partialTranscriptText = text;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "You (live): " : "Assistant (live): ";
  const value = document.createElement("em");
  value.textContent = text;
  partialTranscriptItem.replaceChildren(label, value);
  conversationHistory.follow();
}

interface AssistantSegmentView {
  readonly text: string;
  readonly markdownRuns: readonly MarkdownEmphasisRun[];
  readonly element: HTMLSpanElement;
  readonly separator: HTMLSpanElement | null;
  wordElements: HTMLSpanElement[];
  gapElements: HTMLSpanElement[];
}

function appendAssistantMarkdownRange(
  target: ParentNode,
  text: string,
  runs: readonly MarkdownEmphasisRun[],
  start: number,
  end: number,
): void {
  for (const run of runs) {
    const overlapStart = Math.max(start, run.sourceStart);
    const overlapEnd = Math.min(end, run.sourceEnd);
    if (overlapStart >= overlapEnd) continue;
    const value = document.createTextNode(text.slice(overlapStart, overlapEnd));
    if (run.emphasis === "none") {
      target.append(value);
      continue;
    }
    if (run.emphasis === "italic") {
      const emphasis = document.createElement("em");
      emphasis.append(value);
      target.append(emphasis);
      continue;
    }
    const strong = document.createElement("strong");
    if (run.emphasis === "bold-italic") {
      const emphasis = document.createElement("em");
      emphasis.append(value);
      strong.append(emphasis);
    } else {
      strong.append(value);
    }
    target.append(strong);
  }
}

interface AssistantTurnView {
  readonly assembler: AssistantTurnAssembler;
  readonly item: HTMLLIElement;
  readonly label: HTMLElement;
  readonly content: HTMLSpanElement;
  readonly segments: Map<string, AssistantSegmentView>;
}

const assistantTurns = new Map<string, AssistantTurnView>();
const voiceDeleteControls = new VoiceDeleteControls(deleteVoiceButton, voiceDeleteStatus, {
  credential: () => credential,
  connected: () => controller.state === "connected",
  confirm: (message) => window.confirm(message),
  request: requestVoiceDeleteWire,
  clear: () => {
    clearPartialTranscript();
    for (const item of conversationHistory.clearTranscript(transcript, actionableOperationCard)) {
      transcriptRetention.remove(item);
      forgetEvictedOperationCard(item);
    }
    assistantTurns.clear();
    pendingTaskAnchors.clear();
    syncTranscriptEmptyState();
  },
});
const assistantGenerationAuthority = new AssistantGenerationAuthority(256);

const speechTimings = new SpeechTimingRegistry(32);
const streamMediaStarts = new SpeechMediaStartRegistry(32);
const speechYieldController = new SpeechYieldController<SpeechTiming>(sameSpeechAuthority);
const provisionalSpeechYieldController = new ProvisionalSpeechYieldController<SpeechAuthority>(
  sameSpeechAuthority,
);
let locallySilencedSpeech: SpeechTiming | null = null;
let provisionalSpeechYieldStartedAt: number | null = null;
let provisionalSpeechYieldTimer: number | null = null;
let provisionalSpeechQuietTimer: number | null = null;
let speechYieldPending = false;
let naturalDuplexEnabled = false;
let activeAssistantTurnId: string | null = null;
let activeKaraokeFrame: number | null = null;
let activeKaraokeStreamId: string | null = null;
let activeKaraokeElements: HTMLSpanElement[] = [];
let activeKaraokeGaps: HTMLSpanElement[] = [];
let activeKaraokeIndex = -1;
let activeRemoteTrack: RemoteTrack | null = null;
const playbackOutputGate = new PlaybackOutputGate(writeSpeechRendererOutput);
const playbackVolumeControls = new PlaybackVolumeControls(
  element<HTMLInputElement>("speaker-volume"),
  element<HTMLButtonElement>("speaker-mute"),
  element<HTMLOutputElement>("speaker-volume-status"),
  () => window.localStorage,
  writeSpeechRendererVolume,
);

function refreshAssistantRetention(view: AssistantTurnView): boolean {
  if (!view.item.isConnected) return false;
  updateTranscriptBounded(view.item);
  for (const [turnId, retained] of assistantTurns) {
    if (!retained.item.isConnected) assistantTurns.delete(turnId);
  }
  syncTranscriptEmptyState();
  return view.item.isConnected;
}

function assistantEventIdentity(
  event: PublicEvent,
): { turnId: string; turnGeneration: number; chunkId: string | null } | null {
  const { turnId, turnGeneration, chunkId, segmentId } = event.data;
  const presentationId = segmentId ?? chunkId;
  if (
    typeof turnId !== "string" ||
    turnId.length < 1 ||
    turnId.length > 128 ||
    !Number.isSafeInteger(turnGeneration) ||
    (turnGeneration as number) < 1 ||
    (presentationId !== undefined &&
      (typeof presentationId !== "string" ||
        presentationId.length < 1 ||
        presentationId.length > 128))
  ) {
    return null;
  }
  return {
    turnId,
    turnGeneration: turnGeneration as number,
    chunkId: typeof presentationId === "string" ? presentationId : null,
  };
}

function createAssistantTurn(turnId: string, turnGeneration: number): AssistantTurnView {
  const assembler = new AssistantTurnAssembler(turnId, turnGeneration);
  const item = document.createElement("li");
  item.dataset.role = "assistant";
  item.dataset.partialTranscript = "true";
  item.dataset.turnId = turnId;
  const label = document.createElement("strong");
  label.textContent = "Assistant (live): ";
  const content = document.createElement("span");
  content.className = "assistant-copy";
  item.append(label, content);
  const anchoredCard = pendingTaskAnchors.get(turnId);
  pendingTaskAnchors.clear();
  appendTranscriptBounded(
    item,
    anchoredCard === undefined ? null : conversationHistory.position(anchoredCard),
  );
  for (const [retainedTurnId, retained] of assistantTurns) {
    if (!retained.item.isConnected) assistantTurns.delete(retainedTurnId);
  }
  syncTranscriptEmptyState();
  const view = { assembler, item, label, content, segments: new Map() };
  assistantTurns.set(turnId, view);
  return view;
}

function assistantTurnView(turnId: string, turnGeneration: number): AssistantTurnView | null {
  let existing = assistantTurns.get(turnId);
  if (existing !== undefined && !existing.item.isConnected) {
    assistantTurns.delete(turnId);
    existing = undefined;
  }
  const disposition = assistantGenerationAuthority.disposition(turnId, turnGeneration);
  if (disposition === "create") return createAssistantTurn(turnId, turnGeneration);
  if (disposition === "reject") return null;
  // The authority's high-watermark already equals this generation, so it will
  // keep answering "current". Returning null once the item has been evicted from
  // the bounded transcript would silently discard every remaining chunk of a live
  // turn, so re-create the view instead of dropping the rest of the response.
  if (disposition === "current") {
    return existing ?? createAssistantTurn(turnId, turnGeneration);
  }
  if (existing !== undefined) {
    transcriptRetention.remove(existing.item);
    existing.item.remove();
    assistantTurns.delete(turnId);
  }
  return createAssistantTurn(turnId, turnGeneration);
}

function renderAssistantTurnState(view: AssistantTurnView): void {
  const snapshot = view.assembler.snapshot;
  view.item.dataset.partialTranscript = snapshot.state === "live" ? "true" : "false";
  if (snapshot.state === "interrupted") view.item.dataset.interrupted = "true";
  else delete view.item.dataset.interrupted;
  view.label.textContent =
    snapshot.state === "live"
      ? "Assistant (live): "
      : snapshot.state === "interrupted"
        ? "Assistant (interrupted): "
        : "Assistant: ";
  const unspoken = new Set(snapshot.unspokenChunkIds);
  for (const [chunkId, segment] of view.segments) {
    segment.element.classList.toggle(
      "assistant-unspoken",
      snapshot.state === "interrupted" && unspoken.has(chunkId),
    );
  }
  if (refreshAssistantRetention(view)) conversationHistory.follow();
}

function admitAssistantSegment(event: PublicEvent, text: string): boolean {
  const identity = assistantEventIdentity(event);
  if (identity === null || identity.chunkId === null) return false;
  const view = assistantTurnView(identity.turnId, identity.turnGeneration);
  if (view === null) return false;
  if (view.assembler.tryAdmit(identity.chunkId, text) === null) return false;
  closeActiveUserTurn();
  if (!view.segments.has(identity.chunkId)) {
    const separator = view.segments.size > 0 ? document.createElement("span") : null;
    if (separator !== null) {
      separator.className = "assistant-separator";
      separator.textContent = " ";
      view.content.append(separator);
    }
    const element = document.createElement("span");
    element.className = "assistant-segment";
    element.dataset.chunkId = identity.chunkId;
    const markdownRuns = markdownEmphasisRuns(text);
    appendAssistantMarkdownRange(element, text, markdownRuns, 0, text.length);
    view.content.append(element);
    view.segments.set(identity.chunkId, {
      text,
      markdownRuns,
      element,
      separator,
      wordElements: [],
      gapElements: [],
    });
    for (const timing of speechTimings.forSegment(
      identity.turnId,
      identity.turnGeneration,
      identity.chunkId,
    )) {
      applySpeechTiming(timing);
    }
    const activeTiming =
      activeKaraokeStreamId === null ? undefined : speechTimings.get(activeKaraokeStreamId);
    if (
      activeTiming !== undefined &&
      activeTiming.turnId === identity.turnId &&
      activeTiming.turnGeneration === identity.turnGeneration
    ) {
      projectKaraokeSegmentSuffix(view, activeTiming);
    }
  }
  activeAssistantTurnId = identity.turnId;
  renderAssistantTurnState(view);
  return true;
}

function confirmAssistantSegment(event: PublicEvent): boolean {
  const identity = assistantEventIdentity(event);
  if (identity === null || identity.chunkId === null) return false;
  const view = assistantTurns.get(identity.turnId);
  if (view === undefined || view.assembler.turnGeneration !== identity.turnGeneration) return false;
  view.assembler.confirm(identity.chunkId);
  renderAssistantTurnState(view);
  return true;
}

function completeAssistantTurn(event: PublicEvent): void {
  const identity = assistantEventIdentity(event);
  if (identity === null) return;
  const view = assistantTurns.get(identity.turnId);
  if (view === undefined || view.assembler.turnGeneration !== identity.turnGeneration) return;
  view.assembler.complete();
  renderAssistantTurnState(view);
  if (activeAssistantTurnId === identity.turnId) activeAssistantTurnId = null;
}

function interruptAssistantTurn(turnId: string, turnGeneration: number): void {
  const view = assistantTurns.get(turnId);
  if (view === undefined || view.assembler.turnGeneration !== turnGeneration) return;
  view.assembler.interrupt();
  renderAssistantTurnState(view);
  if (activeAssistantTurnId === turnId) {
    activeAssistantTurnId = null;
    stopKaraoke();
  }
}

function interruptActiveAssistantTurn(): void {
  if (activeAssistantTurnId === null) return;
  const view = assistantTurns.get(activeAssistantTurnId);
  if (view === undefined) {
    activeAssistantTurnId = null;
    stopKaraoke();
    return;
  }
  interruptAssistantTurn(
    activeAssistantTurnId,
    view.assembler.turnGeneration,
  );
}

function interruptAssistantTurnEvent(event: PublicEvent): void {
  const identity = assistantEventIdentity(event);
  if (identity === null) return;
  interruptAssistantTurn(identity.turnId, identity.turnGeneration);
}

function currentSpeechTiming(): SpeechTiming | null {
  const streamId = remoteAudio.dataset.streamId;
  if (typeof streamId !== "string") return null;
  return speechTimings.get(streamId) ?? null;
}

function renderSpeechControl(
  state: "ducked" | "idle" | "ready" | "recover" | "silenced" | "yielding",
): void {
  stopSpeakingButton.hidden = !naturalDuplexEnabled;
  speechRendererState.hidden = !naturalDuplexEnabled;
  speechRendererState.textContent = {
    ducked: "Listening — speech lowered",
    idle: "Speech idle",
    ready: "Speech renderer ready",
    recover: "Speech paused — tap Resume speech",
    silenced: "Speech stopped",
    yielding: "Stopping speech…",
  }[state];
  stopSpeakingButton.textContent = state === "recover" ? "Resume speech" : "Stop speaking";
  stopSpeakingButton.dataset.action = state === "recover" ? "resume" : "stop";
  stopSpeakingButton.disabled = !["ducked", "ready", "recover"].includes(state);
}

function clearProvisionalSpeechYieldTimer(): void {
  if (provisionalSpeechYieldTimer === null) return;
  window.clearTimeout(provisionalSpeechYieldTimer);
  provisionalSpeechYieldTimer = null;
}

function clearProvisionalSpeechQuietTimer(): void {
  if (provisionalSpeechQuietTimer === null) return;
  window.clearTimeout(provisionalSpeechQuietTimer);
  provisionalSpeechQuietTimer = null;
}

function setSpeechRendererVolume(volume: number): void {
  playbackVolumeControls.setAttenuation(volume);
}

function writeSpeechRendererVolume(volume: number): void {
  playbackOutputGate.setVolume(volume);
}

function writeSpeechRendererOutput(volume: number, enabled: boolean): void {
  if (activeRemoteTrack !== null) {
    activeRemoteTrack.mediaStreamTrack.enabled = enabled;
  }
  if (activeRemoteTrack instanceof RemoteAudioTrack) {
    activeRemoteTrack.setVolume(volume);
  } else {
    remoteAudio.volume = volume;
  }
}

function setSpeechRendererEnabled(enabled: boolean): void {
  playbackOutputGate.setRendererEnabled(enabled);
}

function beginProvisionalSpeechYield(startedAt = performance.now()): void {
  clearProvisionalSpeechQuietTimer();
  const timing = currentSpeechTiming();
  if (
    !provisionalSpeechYieldAllowed(
      naturalDuplexEnabled,
      activeRemoteTrack !== null,
      timing !== null,
      remoteAudio.paused,
      speechYieldPending,
      locallySilencedSpeech !== null,
    )
  ) return;
  const onset = provisionalSpeechYieldController.begin(timing);
  if (onset === null) return;
  setSpeechRendererVolume(provisionalSpeechVolume);
  renderSpeechControl("ducked");
  if (onset.firstOnset) {
    provisionalSpeechYieldStartedAt = startedAt;
    addMarker("microphone_onset_to_attenuation", startedAt);
    clearProvisionalSpeechYieldTimer();
    provisionalSpeechYieldTimer = window.setTimeout(() => {
      provisionalSpeechYieldTimer = null;
      expireProvisionalSpeechYield("local_voice_claim_timeout");
    }, provisionalSpeechYieldTimeoutMs);
  } else {
    addMarker("local_voice_reattenuated");
  }
}

function quietProvisionalSpeechYield(): void {
  const pending = provisionalSpeechYieldController.pending;
  const current = currentSpeechTiming();
  if (
    pending === null ||
    current === null ||
    !sameSpeechAuthority(pending, current) ||
    !provisionalSpeechYieldController.attenuated ||
    provisionalSpeechQuietTimer !== null
  ) return;
  provisionalSpeechQuietTimer = window.setTimeout(() => {
    provisionalSpeechQuietTimer = null;
    if (
      microphoneSignalMonitor.isActive ||
      !provisionalSpeechYieldController.quiet(currentSpeechTiming())
    ) return;
    setSpeechRendererVolume(1);
    renderSpeechControl("ready");
    const startedAt = provisionalSpeechYieldStartedAt;
    if (startedAt !== null) addMarker("microphone_onset_to_recovery", startedAt);
  }, provisionalSpeechQuietReleaseMs);
}

function settleProvisionalSpeechYield(
  authority: SpeechAuthority,
  committed: boolean,
  marker: string,
): void {
  const current = currentSpeechTiming();
  const disposition = provisionalSpeechYieldController.settle(authority, current, committed);
  if (disposition === "ignored") return;
  clearProvisionalSpeechQuietTimer();
  clearProvisionalSpeechYieldTimer();
  const startedAt = provisionalSpeechYieldStartedAt;
  provisionalSpeechYieldStartedAt = null;
  addMarker(marker);
  if (disposition === "silenced" && current !== null) {
    locallySilencedSpeech = current;
    remoteAudio.pause();
    setSpeechRendererEnabled(false);
    setSpeechRendererVolume(0);
    stopKaraoke();
    renderSpeechControl("silenced");
    if (startedAt !== null) addMarker("microphone_onset_to_committed_silence", startedAt);
  } else if (disposition === "recover") {
    setSpeechRendererVolume(1);
    renderSpeechControl("ready");
  } else {
    setSpeechRendererVolume(1);
    renderSpeechControl("idle");
  }
}

function expireProvisionalSpeechYield(marker: string): void {
  if (provisionalSpeechYieldController.expire() === null) return;
  clearProvisionalSpeechQuietTimer();
  clearProvisionalSpeechYieldTimer();
  provisionalSpeechYieldStartedAt = null;
  setSpeechRendererVolume(1);
  addMarker(marker);
  renderSpeechControl(currentSpeechTiming() === null ? "idle" : "ready");
}

function resetProvisionalSpeechYield(): void {
  clearProvisionalSpeechQuietTimer();
  clearProvisionalSpeechYieldTimer();
  provisionalSpeechYieldController.reset();
  provisionalSpeechYieldStartedAt = null;
  setSpeechRendererVolume(1);
}

function resetSpeechYield(): void {
  resetProvisionalSpeechYield();
  speechYieldController.reset();
  locallySilencedSpeech = null;
  speechYieldPending = false;
  renderSpeechControl("idle");
}

async function recoverSpeechRenderer(): Promise<void> {
  if (activeRemoteTrack === null || currentSpeechTiming() === null) {
    renderSpeechControl("idle");
    return;
  }
  locallySilencedSpeech = null;
  setSpeechRendererEnabled(true);
  setSpeechRendererVolume(
    provisionalSpeechYieldController.attenuated ? provisionalSpeechVolume : 1,
  );
  try {
    await remoteAudio.play();
    renderSpeechControl("ready");
    addMarker("speech_renderer_recovered");
  } catch {
    renderSpeechControl("recover");
    addMarker("speech_renderer_recovery_required");
  }
}

function parseYieldMatch(value: unknown): boolean {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error("yield response is invalid");
  }
  const record = value as Record<string, unknown>;
  if (
    Object.keys(record).sort().join(",") !== "matched,version" ||
    typeof record.matched !== "boolean" ||
    record.version !== 1
  ) {
    throw new Error("yield response is invalid");
  }
  return record.matched;
}

async function requestSpeechYield(): Promise<void> {
  if (!naturalDuplexEnabled) return;
  const activeCredential = credential;
  if (activeCredential === null || activeRemoteTrack === null) return;
  resetProvisionalSpeechYield();
  const claim = speechYieldController.claim(currentSpeechTiming());
  if (claim === null) return;
  locallySilencedSpeech = claim;
  speechYieldPending = true;
  remoteAudio.pause();
  setSpeechRendererEnabled(false);
  setSpeechRendererVolume(0);
  stopKaraoke();
  renderSpeechControl("yielding");
  addMarker("stop_speaking_requested");
  let matched = false;
  try {
    const response = await fetch("/api/v1/yield", {
      method: "POST",
      headers: {
        ...authorization(activeCredential.token),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        turnId: claim.turnId,
        turnGeneration: claim.turnGeneration,
        chunkId: claim.chunkId,
        streamId: claim.streamId,
      }),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal: AbortSignal.timeout(stopRequestTimeoutMs),
    });
    if (!response.ok) throw new Error("yield request rejected");
    matched = parseYieldMatch(await response.json());
  } catch {
    addMarker("speech_yield_failed");
  }
  speechYieldPending = false;
  const disposition = speechYieldController.settle(claim, currentSpeechTiming(), matched);
  if (disposition === "silenced") {
    renderSpeechControl("silenced");
    return;
  }
  if (disposition === "recover") await recoverSpeechRenderer();
}

function reconcileProvisionalSpeechAuthority(timing: SpeechTiming | null): void {
  if (
    !naturalDuplexEnabled ||
    timing === null ||
    remoteAudio.dataset.streamId !== timing.streamId
  ) {
    return;
  }
  if (
    provisionalSpeechYieldController.pending !== null &&
    !sameSpeechAuthority(provisionalSpeechYieldController.pending, timing)
  ) {
    const pending = provisionalSpeechYieldController.pending;
    if (
      pending.turnId === timing.turnId &&
      pending.turnGeneration === timing.turnGeneration
    ) {
      provisionalSpeechYieldController.replace(timing);
      setSpeechRendererVolume(
        provisionalSpeechYieldController.attenuated ? provisionalSpeechVolume : 1,
      );
      addMarker("local_voice_claim_authority_replaced");
    } else {
      expireProvisionalSpeechYield("local_voice_claim_superseded");
    }
  }
  if (
    locallySilencedSpeech !== null &&
    !sameSpeechAuthority(locallySilencedSpeech, timing) &&
    !speechYieldPending
  ) {
    locallySilencedSpeech = null;
  }
  if (locallySilencedSpeech !== null) {
    renderSpeechControl(speechYieldPending ? "yielding" : "silenced");
  } else {
    if (microphoneSignalMonitor.isActive) beginProvisionalSpeechYield();
    renderSpeechControl(provisionalSpeechYieldController.attenuated ? "ducked" : "ready");
    if (remoteAudio.paused) void recoverSpeechRenderer();
  }
}

function applySpeechTiming(timing: SpeechTiming): void {
  speechTimings.admit(timing);
  reconcileProvisionalSpeechAuthority(timing);
  if (!naturalDuplexEnabled) {
    resetProvisionalSpeechYield();
    locallySilencedSpeech = null;
    speechYieldPending = false;
  }
  if (
    activeRemoteTrack !== null &&
    remoteAudio.dataset.streamId === timing.streamId
  ) {
    streamMediaStarts.beginPassage(timing.chunkId, remoteAudio.currentTime);
    window.requestAnimationFrame(() => observeSpeechPassageStart(timing, 0));
    receiveStatsSampler.chunkStarted();
  }
  const view = assistantTurns.get(timing.presentationTurnId);
  if (view === undefined || view.assembler.turnGeneration !== timing.turnGeneration) return;
  const segment = view.segments.get(timing.segmentId);
  if (segment === undefined || timing.words.some((word) => word.textEnd > segment.text.length)) return;

  const fragment = document.createDocumentFragment();
  const wordElements: HTMLSpanElement[] = [];
  const gapElements: HTMLSpanElement[] = [];
  let offset = 0;
  for (const word of timing.words) {
    const gap = document.createElement("span");
    gap.className = "karaoke-gap karaoke-pending";
    appendAssistantMarkdownRange(
      gap,
      segment.text,
      segment.markdownRuns,
      offset,
      word.textStart,
    );
    fragment.append(gap);
    gapElements.push(gap);
    const element = document.createElement("span");
    element.className = "karaoke-word karaoke-pending";
    appendAssistantMarkdownRange(
      element,
      segment.text,
      segment.markdownRuns,
      word.textStart,
      word.textEnd,
    );
    fragment.append(element);
    wordElements.push(element);
    offset = word.textEnd;
  }
  const trailingGap = document.createElement("span");
  trailingGap.className = "karaoke-gap karaoke-pending";
  appendAssistantMarkdownRange(
    trailingGap,
    segment.text,
    segment.markdownRuns,
    offset,
    segment.text.length,
  );
  fragment.append(trailingGap);
  gapElements.push(trailingGap);
  segment.element.replaceChildren(fragment);
  segment.wordElements = wordElements;
  segment.gapElements = gapElements;
  if (!refreshAssistantRetention(view)) return;
  maybeStartKaraoke(timing.streamId);
}

function observeSpeechPassageStart(timing: SpeechTiming, attempt: number): void {
  if (
    activeRemoteTrack === null ||
    remoteAudio.dataset.streamId !== timing.streamId ||
    speechTimings.get(timing.streamId) !== timing
  ) {
    return;
  }
  const mediaStart = streamMediaStarts.observePassage(timing.chunkId, remoteAudio.currentTime);
  if (mediaStart !== undefined) {
    maybeStartKaraoke(timing.streamId);
    return;
  }
  if (attempt >= 600) {
    addMarker("speech_passage_media_stalled");
    return;
  }
  window.requestAnimationFrame(() => observeSpeechPassageStart(timing, attempt + 1));
}

function stopKaraoke(complete = false): void {
  if (activeKaraokeFrame !== null) window.cancelAnimationFrame(activeKaraokeFrame);
  activeKaraokeFrame = null;
  activeKaraokeStreamId = null;
  for (const element of activeKaraokeElements) {
    element.classList.remove("karaoke-active", "karaoke-pending");
    if (complete) element.classList.add("karaoke-complete");
  }
  for (const gap of activeKaraokeGaps) gap.classList.remove("karaoke-pending");
  activeKaraokeElements = [];
  activeKaraokeGaps = [];
  activeKaraokeIndex = -1;
}

function projectKaraokeSegmentSuffix(view: AssistantTurnView, activeTiming: SpeechTiming): void {
  const entries = [...view.segments.entries()];
  const states = karaokeSegmentPendingStates(
    entries.map(([chunkId]) => chunkId),
    activeTiming,
  );
  entries.forEach(([, segment], index) => {
    const pending = states[index] ?? false;
    segment.element.classList.toggle("karaoke-pending", pending);
    segment.separator?.classList.toggle("karaoke-pending", pending);
  });
}

function projectKaraokeGaps(segment: AssistantSegmentView, completedWordCount: number): void {
  const states = karaokeGapPendingStates(segment.wordElements.length, completedWordCount);
  segment.gapElements.forEach((gap, index) => {
    gap.classList.toggle("karaoke-pending", states[index] ?? false);
  });
}

function maybeStartKaraoke(streamId: string): void {
  const timing = speechTimings.get(streamId);
  const mediaStart = timing === undefined ? undefined : streamMediaStarts.getPassage(timing.chunkId);
  if (timing === undefined || mediaStart === undefined) return;
  const view = assistantTurns.get(timing.presentationTurnId);
  const segment = view?.segments.get(timing.segmentId);
  if (segment === undefined || segment.wordElements.length !== timing.words.length) return;

  stopKaraoke();
  activeKaraokeStreamId = streamId;
  activeKaraokeElements = segment.wordElements;
  activeKaraokeGaps = segment.gapElements;
  projectKaraokeSegmentSuffix(view!, timing);
  const clock = new SpeechKaraokeClock(timing, mediaStart);
  const tick = (): void => {
    if (activeKaraokeStreamId !== streamId || remoteAudio.dataset.streamId !== streamId) return;
    const index = clock.wordIndexAt(remoteAudio.currentTime);
    if (index === -1) {
      stopKaraoke(true);
      return;
    }
    if (index === -2) {
      if (activeKaraokeIndex >= 0) projectKaraokeGaps(segment, activeKaraokeIndex + 1);
      const previous = activeKaraokeElements[activeKaraokeIndex];
      previous?.classList.remove("karaoke-active", "karaoke-pending");
      previous?.classList.add("karaoke-complete");
      activeKaraokeIndex = -2;
      activeKaraokeFrame = window.requestAnimationFrame(tick);
      return;
    }
    if (index !== activeKaraokeIndex) {
      const firstChanged = Math.max(0, activeKaraokeIndex);
      for (let completed = firstChanged; completed < index; completed += 1) {
        const element = activeKaraokeElements[completed];
        element?.classList.remove("karaoke-active", "karaoke-pending");
        element?.classList.add("karaoke-complete");
      }
      activeKaraokeElements[activeKaraokeIndex]?.classList.remove("karaoke-active");
      const current = activeKaraokeElements[index];
      current?.classList.remove("karaoke-pending");
      current?.classList.add("karaoke-active");
      projectKaraokeGaps(segment, index);
      activeKaraokeIndex = index;
    }
    activeKaraokeFrame = window.requestAnimationFrame(tick);
  };
  activeKaraokeFrame = window.requestAnimationFrame(tick);
}

function addObjectiveMarker(event: PublicEvent): void {
  const item = document.createElement("li");
  item.textContent = `${event.kind}: server monotonic ${event.monotonicMs.toFixed(1)} ms`;
  appendBounded(markers, item, markerRetention);
}

function addObjectiveLatency(event: PublicEvent): void {
  const role = typeof event.data.role === "string" ? event.data.role : undefined;
  const latency = objectiveLatency.observe(event.kind, event.monotonicMs, role);
  if (latency === null) return;
  const item = document.createElement("li");
  item.textContent = `${latency.name}: ${latency.durationMs.toFixed(1)} ms`;
  appendBounded(markers, item, markerRetention);
  const statistics = responseLatency.observe(latency);
  if (latency.name === "transcript_to_first_token") {
    latencyLast.textContent = formatLatencyDuration(statistics.lastMs);
    latencyAverage.textContent = formatLatencyDuration(statistics.averageMs);
  }
}

function projectPublicEvent(event: PublicEvent): void {
  if (event.kind === "voice_conversation_cleared") {
    voiceDeleteControls.cleared();
  } else if (event.kind === "session_ready") {
    naturalDuplexEnabled = naturalDuplexProfileEnabled({
      conversationProfile: event.data.conversationProfile,
      mode: event.data.mode,
    });
    const speechRuntime = parseSpeechRuntime({
      sttModel: event.data.sttModel,
      sttProvider: event.data.sttProvider,
      ttsModel: event.data.ttsModel,
      ttsProvider: event.data.ttsProvider,
    });
    [
      speechRuntime.sttProvider,
      speechRuntime.sttModel,
      speechRuntime.ttsProvider,
      speechRuntime.ttsModel,
    ].forEach((value, index) => {
      speechFields[index]!.textContent = value;
    });
    renderSpeechControl("idle");
  } else if (event.kind === "voice_input_ready") {
    confirmServerVoicePath(event.data.generation, event.data.mediaIncarnation);
  } else if (event.kind === "voice_activity_started") {
    addMarker("server_vad_speech_started");
  } else if (event.kind === "voice_activity_ended") {
    addMarker("server_vad_speech_ended");
  } else if (event.kind === "barge_in_non_speech_suppressed") {
    if (Object.keys(event.data).length > 0) {
      settleProvisionalSpeechYield(
        parseSpeechAuthority(event.data),
        false,
        "server_non_speech_released",
      );
    }
  } else if (event.kind === "session_model") {
    const configuration = parseSessionModelConfiguration(event.data);
    element<HTMLElement>("local-model-context").hidden = !("version" in configuration);
    formatSessionModelConfiguration(configuration).forEach((row, index) => {
      modelFields[index]!.textContent = row[1];
    });
    if (configuration.reportsTokenUsage) usageFields[0].textContent = "Waiting for first turn";
  } else if (event.kind === "session_usage") {
    const usage = parseSessionTokenUsage(event.data);
    formatSessionTokenUsage(usage).forEach((row, index) => {
      usageFields[index]!.textContent = row[1];
    });
    if (usage.contextWindowTokens !== null) {
      modelFields[5].textContent = `${usage.contextWindowTokens.toLocaleString("en-US")} tokens`;
    }
  } else if (event.kind === "knowledge_timing") {
    const route = event.data.route;
    const backend = event.data.backend;
    const outcome = event.data.outcome;
    const timings = [event.data.lastMs, event.data.p50Ms, event.data.p95Ms];
    if (
      typeof route === "string" &&
      typeof backend === "string" &&
      typeof outcome === "string" &&
      timings.every((value) => typeof value === "number")
    ) {
      knowledgeRoute.textContent = `${route} · ${backend} · ${outcome}`;
      timings.forEach((value, index) => {
        knowledgeLatencyFields[index]!.textContent = formatLatencyDuration(value as number);
      });
    }
  } else if (event.kind === "capture_status") {
    evidenceControls.projectStatus(parseCaptureStatus(event.data));
  } else if (event.kind === "search_egress_status") {
    searchEgressControls.projectStatus(parseSearchEgressStatus(event.data));
  } else if (event.kind === "assistant_text_generated") {
    const text = event.data.text;
    if (typeof text === "string") admitAssistantSegment(event, text);
  } else if (event.kind === "transcript_partial") {
    const text = event.data.text;
    const role = event.data.role;
    if (typeof text === "string" && (role === "user" || role === "assistant")) {
      if (role === "assistant") {
        if (
          (typeof event.data.segmentId === "string" || admitAssistantSegment(event, text)) &&
          partialTranscriptRole === "assistant"
        ) {
          clearPartialTranscript();
        }
      } else {
        updatePartialTranscript(role, text);
      }
    }
  } else if (event.kind === "transcript_final") {
    const text = event.data.text;
    const role = event.data.role;
    if (typeof text === "string" && (role === "user" || role === "assistant")) {
      if (role === "assistant") {
        const identity = assistantEventIdentity(event);
        if (identity !== null && activeRemoteTrack !== null) {
          // One receive-stats sample per delivered publication, from its last chunk's start.
          recordReceiveStatsDisposition();
        }
        if (identity === null) {
          addTranscript("Assistant", text);
        } else if (typeof event.data.segmentId === "string") {
          confirmAssistantSegment(event);
        } else if (admitAssistantSegment(event, text)) {
          confirmAssistantSegment(event);
        }
      } else {
        projectUserTranscript("authoritative-event", text);
      }
    }
  } else if (event.kind === "speech_timing") {
    const timing = parseSpeechTiming(event.data);
    if (timing !== null) applySpeechTiming(timing);
  } else if (event.kind === "assistant_turn_completed") {
    completeAssistantTurn(event);
  } else if (event.kind === "assistant_turn_interrupted") {
    interruptAssistantTurnEvent(event);
  } else if (
    event.kind === "speech_ended" ||
    event.kind === "interrupt_requested" ||
    event.kind === "session_stopped"
  ) {
    if (event.kind === "interrupt_requested" && Object.keys(event.data).length > 0) {
      settleProvisionalSpeechYield(
        parseSpeechAuthority(event.data),
        true,
        "server_floor_claim_committed",
      );
    }
    if (event.kind !== "interrupt_requested") {
      if (event.kind === "session_stopped") {
        interruptActiveAssistantTurn();
        closeActiveUserTurn();
      }
      const disposition = partialTranscriptDisposition(event.kind, partialTranscriptRole);
      if (disposition === "retain-interrupted") {
        retainInterruptedAssistantTranscript();
      } else if (disposition === "clear") {
        clearPartialTranscript();
      }
    }
  } else if (event.kind === "task_state") {
    projectTaskStateCard(event);
  } else if (event.kind === "task_result") {
    projectTaskResult(event);
  } else if (event.kind === "approval_state") {
    projectApprovalCard(event.data);
  } else if (event.kind === "task_proposal") {
    taskProposalControls.project(event.data);
  }
  addObjectiveLatency(event);
  addObjectiveMarker(event);
}

async function pollPublicEvents(signal: AbortSignal): Promise<void> {
  let consecutiveFailures = 0;
  while (!signal.aborted) {
    try {
      const activeCredential = credential;
      if (activeCredential === null) return;
      const response = await fetch("/api/v2/events", {
        method: "POST",
        headers: {
          ...authorization(activeCredential.token),
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ after: eventSequence }),
        cache: "no-store",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        signal,
      });
      if (!response.ok) {
        if ([403, 404, 405].includes(response.status)) {
          throw new RequiredEventsProtocolRefused();
        }
        throw new Error("public event projection rejected");
      }
      const batch = parseEventBatch(await response.json());
      if (batch.version !== 2) throw new RequiredEventsProtocolRefused();
      if (signal.aborted) return;
      for (const event of batch.events) {
        if (event.sequence !== eventSequence + 1) {
          throw new Error("public event sequence gap");
        }
        projectPublicEvent(event);
        eventSequence = event.sequence;
      }
      consecutiveFailures = 0;
      eventPollFailurePolicy.recordSuccess();
      await new Promise<void>((resolve) =>
        window.setTimeout(resolve, eventPollIntervalMs),
      );
    } catch (error) {
      if (signal.aborted) return;
      consecutiveFailures += 1;
      const protocolRefused = error instanceof RequiredEventsProtocolRefused;
      if (protocolRefused || eventPollFailurePolicy.recordFailure() === "terminal") {
        if (controller.state === "stopping") return;
        if (!protocolRefused) {
          try {
            await recoverProjectionResync(signal);
            return;
          } catch (resyncError) {
            if (signal.aborted) return;
            error = resyncError;
          }
        }
        const failureGeneration = lifecycleAuthority.issue();
        const observedStopVersion = sessionStopVersion;
        let superseded = false;
        let refused: ConnectionFailure | null = null;
        try {
          if (eventPolling?.signal === signal) {
            eventPolling.abort();
            eventPolling = null;
          }
          await disconnectLocal();
          if (!lifecycleAuthority.owns(failureGeneration)) {
            superseded = true;
            return;
          }
          if (observedStopVersion !== sessionStopVersion) return;
          refused = {
            stage: "projection",
            category: protocolRefused ? "request-refused" : connectionFailureCategory(error),
          };
          connectionFailure = refused;
          controller.failed();
          if (protocolRefused) {
            addMarker("event_protocol_v2_refused");
            connectionRecovery.textContent =
              "Required v2 event updates were refused. Update the host or verify session authorization.";
          }
          throw error;
        } finally {
          if (refused !== null) console.info(`[connection-recovery] ${JSON.stringify(refused)}`);
          if (superseded) recordSupersededRecovery("projection");
        }
      }
      addMarker("event_projection_retry");
      await new Promise<void>((resolve) =>
        window.setTimeout(resolve, Math.min(1600, 100 * 2 ** consecutiveFailures)),
      );
    }
  }
}

document.addEventListener("visibilitychange", () => {
  eventPollFailurePolicy.visibilityChanged(document.visibilityState);
});

function setInteractive(connected: boolean): void {
  taskProposalControls.refresh();
  for (const view of approvalCardViews.values()) renderApprovalCardAuthority(view);
  muteButton.disabled = !connected || activeMicrophoneTrack === null || microphoneMutePending;
  typedInput.disabled = !connected;
  sendButton.disabled = !connected;
  evidenceControls.setInteractive(connected);
  searchEgressControls.setInteractive(connected);
  voiceSelect.disabled = !connected || selectedVoice === null;
  if (voiceControl !== null) voiceControl.hidden = selectedVoice === null;
  const modelInteractive = connected && selectableModels !== null && !modelSelectionPending;
  modelSelect.disabled = !modelInteractive;
  effortSelect.disabled = !modelInteractive || modelSelect.value === "";
  renderLocalModelPicker();
}

function renderMicrophoneMute(): void {
  const action = userMicrophoneMuted ? "Unmute microphone" : "Mute microphone";
  muteButton.setAttribute("aria-label", action);
  muteButton.title = action;
  muteButton.setAttribute("aria-pressed", String(userMicrophoneMuted));
  muteButton.dataset.muted = String(userMicrophoneMuted);
  microphoneSignalMonitor.setMuted(userMicrophoneMuted);
}

async function toggleMicrophoneMute(): Promise<void> {
  if (activeMicrophoneTrack === null || controller.state !== "connected" || microphoneMutePending) {
    return;
  }
  const requested = !userMicrophoneMuted;
  microphoneMutePending = true;
  setInteractive(true);
  try {
    await reconnectMicrophoneQueue.run(async () => {
      const track = activeMicrophoneTrack;
      if (track === null || controller.state !== "connected") return;
      const committed = await settleMicrophoneMuteChoice(
        track,
        requested,
        async (candidate) => {
          await candidate.mute();
        },
        async (candidate) => {
          await candidate.unmute();
        },
        (candidate) => microphoneMuteSettlementIsCurrent(candidate, activeMicrophoneTrack),
      );
      if (!committed) return;
      userMicrophoneMuted = requested;
      renderMicrophoneMute();
      addMarker(requested ? "microphone_muted" : "microphone_unmuted");
    });
  } catch {
    addMarker("microphone_mute_failed");
  } finally {
    microphoneMutePending = false;
    setInteractive(controller.state === "connected");
  }
}

function unavailableSelection(label: string): HTMLOptionElement {
  const option = new Option(label, "");
  option.disabled = true;
  return option;
}

function renderModelSelection(
  catalog: ModelCatalog,
  selectedModel = catalog.selectedModel,
  selectedEffort = catalog.selectedEffort,
): void {
  const model = catalog.models.find((item) => item.model === selectedModel);
  modelSelect.replaceChildren(
    ...catalog.models.map((model) => {
      const option = document.createElement("option");
      option.value = model.model;
      option.textContent = model.displayName;
      option.title = model.description;
      return option;
    }),
  );
  if (model === undefined) {
    modelSelect.prepend(unavailableSelection("Choose an available model"));
    modelSelect.value = "";
    effortSelect.replaceChildren(unavailableSelection("Choose a model first"));
    effortSelect.value = "";
    return;
  }
  modelSelect.value = selectedModel;
  effortSelect.replaceChildren(
    ...model.supportedEfforts.map((effort) => {
      const option = document.createElement("option");
      option.value = effort;
      option.textContent = reasoningEffortLabel(effort);
      return option;
    }),
  );
  if (model.supportedEfforts.includes(selectedEffort)) {
    effortSelect.value = selectedEffort;
  } else {
    effortSelect.prepend(unavailableSelection("Choose an available effort"));
    effortSelect.value = "";
  }
}

async function loadModelConfiguration(
  activeCredential: BootstrapCredential,
  connectGeneration: object,
): Promise<boolean> {
  const response = await fetch("/api/v1/models", {
    method: "POST",
    headers: authorization(activeCredential.token),
    body: null,
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  const configuration = response.ok ? parseModelCatalog(await response.json()) : null;
  if (!lifecycleAuthority.owns(connectGeneration)) return false;
  if (configuration === null) {
    selectableModels = null;
    modelSelectionState.textContent = "Live selection is unavailable for this provider.";
    modelSelectionState.dataset.state = "error";
    setInteractive(controller.state === "connected");
    addMarker("model_catalog_unavailable");
    return true;
  }
  selectableModels = configuration;
  renderModelSelection(selectableModels);
  modelSelectionState.textContent = effortSelect.value === ""
    ? `Current setting ${configuration.selectedModel} (${configuration.selectedEffort}) is unavailable for selection.`
    : "Selected-model Codex options. Ultra is the highest provider effort.";
  modelSelectionState.dataset.state = "ready";
  setInteractive(controller.state === "connected");
  addMarker(`model_catalog_loaded_${selectableModels.models.length}`);
  return true;
}

async function changeModelConfiguration(model: string, effort: string): Promise<void> {
  const activeCredential = credential;
  const previous = selectableModels;
  if (activeCredential === null || previous === null || modelSelectionPending || model === "") return;
  const requested = modelSelectionFor(previous, model, effort);
  renderModelSelection(previous, requested.model, requested.effort);
  modelSelectionPending = true;
  modelSelectionState.textContent = "Applying after the active turn…";
  delete modelSelectionState.dataset.state;
  setInteractive(controller.state === "connected");
  let invalidAcknowledgment = false;
  try {
    const response = await fetch("/api/v1/model", {
      method: "POST",
      headers: {
        ...authorization(activeCredential.token),
        "Content-Type": "application/json",
      },
      body: JSON.stringify(requested),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    if (!response.ok) throw new Error("model selection rejected");
    const updated = parseModelCatalog(await response.json());
    if (
      updated.selectedModel !== requested.model ||
      updated.selectedEffort !== requested.effort ||
      !updated.models.some((item) => item.model === requested.model && item.supportedEfforts.includes(requested.effort))
    ) {
      invalidAcknowledgment = true;
      throw new Error("model selection response did not confirm the requested configuration");
    }
    selectableModels = updated;
    renderModelSelection(updated);
    modelSelectionState.textContent = "Accepted. Applies to the next turn.";
    modelSelectionState.dataset.state = "ready";
    addMarker(`model_changed_${selectableModels.selectedModel}_${selectableModels.selectedEffort}`);
  } catch {
    selectableModels = previous;
    renderModelSelection(previous);
    modelSelectionState.textContent = "Selection failed; previous settings retained.";
    modelSelectionState.dataset.state = "error";
    addMarker("model_change_failed");
  } finally {
    if (invalidAcknowledgment) {
      console.info(`[model-change-refusal] ${JSON.stringify({ version: 1, category: "invalid_acknowledgment" })}`);
    }
    modelSelectionPending = false;
    setInteractive(controller.state === "connected");
  }
}

async function applyOutputStyle(
  activeCredential: BootstrapCredential,
  current: () => boolean,
): Promise<void> {
  await outputStyleControls.sync(async style => {
    const styleCredential = credential;
    if (styleCredential === null || styleCredential.participantIdentity !== activeCredential.participantIdentity) {
      throw new Error("style session is stale");
    }
    const abort = new AbortController();
    const timer = window.setTimeout(() => abort.abort(), 5_000);
    try {
      const response = await fetch("/api/v1/output-style", {
        method: "POST",
        headers: {...authorization(styleCredential.token), "Content-Type": "application/json"},
        body: JSON.stringify({style}), cache: "no-store", credentials: "omit",
        referrerPolicy: "no-referrer", signal: abort.signal,
      });
      return response.ok ? await response.json() : null;
    } finally { window.clearTimeout(timer); }
  }, () => current() && credential?.participantIdentity === activeCredential.participantIdentity);
}

async function loadVoiceConfiguration(
  activeCredential: BootstrapCredential,
  connectGeneration: object,
): Promise<boolean> {
  const response = await fetch("/api/v1/voices", {
    method: "POST",
    headers: authorization(activeCredential.token),
    body: null,
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw new Error("voice configuration rejected");
  const configuration = parseVoiceConfiguration(await response.json());
  if (!lifecycleAuthority.owns(connectGeneration)) return false;
  voiceSelect.replaceChildren();
  for (const voice of configuration.voices) {
    const option = document.createElement("option");
    option.value = voice;
    option.textContent = voice;
    voiceSelect.append(option);
  }
  selectedVoice = configuration.selectedVoice;
  if (selectedVoice !== null) voiceSelect.value = selectedVoice;
  setInteractive(controller.state === "connected");
  addMarker(`voice_catalog_loaded_${configuration.voices.length}`);
  return true;
}

async function changeVoice(voice: string): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null || selectedVoice === null) return;
  const previous = selectedVoice;
  voiceSelect.disabled = true;
  try {
    const response = await fetch("/api/v1/voice", {
      method: "POST",
      headers: {
        ...authorization(activeCredential.token),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ voice }),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    if (!response.ok) throw new Error("voice selection rejected");
    selectedVoice = voice;
    addMarker(`voice_changed_${voice}`);
  } catch {
    voiceSelect.value = previous;
    addMarker("voice_change_failed");
  } finally {
    voiceSelect.disabled = controller.state !== "connected";
  }
}

function renderConnectionPresentation(state = controller.state): void {
  const presentation = connectionPresentation(state, microphoneReady, voicePathState);
  stateOutput.textContent = presentation.label;
  connectionStatus.dataset.state = presentation.presentationState;
  readinessHeadline.textContent = presentation.headline;
  readinessDetail.textContent = presentation.detail;
  renderConnectionRecovery(connectionRecovery, connectionFailure, canStartSession(), remoteStopRequired);
  voiceDeleteControls.render();
}

function clearVoicePathReadinessTimer(): void {
  if (voicePathReadinessTimer === null) return;
  window.clearTimeout(voicePathReadinessTimer);
  voicePathReadinessTimer = null;
}

function waitForServerVoicePath(): void {
  clearVoicePathReadinessTimer();
  if (microphoneReady !== true || voicePathState === "ready") return;
  voicePathState = "waiting";
  renderConnectionPresentation();
  voicePathReadinessTimer = window.setTimeout(() => {
    voicePathReadinessTimer = null;
    if (microphoneReady !== true || voicePathState !== "waiting") return;
    voicePathState = "timed-out";
    renderConnectionPresentation();
    addMarker("voice_input_server_timeout");
  }, voicePathReadinessTimeoutMs);
}

function confirmServerVoicePath(generation: unknown, incarnation: unknown): void {
  if (
    !Number.isSafeInteger(generation) ||
    !Number.isSafeInteger(incarnation) ||
    !microphoneReadinessAuthority.accepts(
      generation as number,
      incarnation as number,
      room,
      activeMicrophoneTrack,
      controller.state,
    )
  ) {
    addMarker("voice_input_server_stale");
    return;
  }
  if (voicePathState === "ready") return;
  clearVoicePathReadinessTimer();
  voicePathState = "ready";
  renderConnectionPresentation();
  addMarker("voice_input_server_confirmed");
}

function canStartSession(): boolean {
  return stableLaunch || capability !== null || credential !== null;
}

function renderSessionToggle(state = controller.state): void {
  const toggle = sessionTogglePresentation(
    state,
    canStartSession(),
    remoteStopRequired,
  );
  const localSelectionReady = localModelAllowsConnection();
  const actionBlockedByLocalSelection = toggle.action === "connect" && !localSelectionReady;
  sessionToggleButton.textContent = actionBlockedByLocalSelection
    ? localModelDiscoveryState === "loading" || localModelDiscoveryState === "error"
      ? "Check local model"
      : localModelCatalog?.state === "preparing"
        ? "Refresh host status"
        : localModelSelect.value === ""
          ? "Choose model"
          : "Choose context"
    : toggle.label;
  sessionToggleButton.disabled = toggle.disabled || actionBlockedByLocalSelection;
  sessionToggleButton.classList.toggle("primary", toggle.action === "connect");
  sessionToggleButton.classList.toggle("danger", toggle.action === "stop");
}

controller.subscribe((state) => {
  renderConnectionPresentation(state);
  renderSessionToggle(state);
  setInteractive(state === "connected");
  for (const view of taskCardViews.values()) view.cancellation.refresh();
});

async function loadMicrophones(): Promise<void> {
  const enumerationGeneration = microphoneEnumerationAuthority.issue();
  let devices: MediaDeviceInfo[];
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    if (microphoneEnumerationAuthority.owns(enumerationGeneration)) {
      addMarker("microphone_enumeration_failed");
    }
    return;
  }
  if (!microphoneEnumerationAuthority.owns(enumerationGeneration)) return;
  const selected = microphoneSelect.value;
  const options = microphoneDeviceChoices(devices).map((device) => {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label;
    return option;
  });
  const systemDefault = document.createElement("option");
  systemDefault.value = "";
  systemDefault.textContent = "System default";
  microphoneSelect.replaceChildren(systemDefault, ...options);
  microphoneSelect.value = options.some((option) => option.value === selected) ? selected : "";
}

function authorization(token: string): HeadersInit {
  return {
    Authorization: `Bearer ${token}`,
  };
}

function localModelCapacity(value: number | null): string {
  return value === null ? "Unknown" : `${value.toLocaleString("en-US")} tokens`;
}

function localModelLifecycleIsLocked(): boolean {
  return credential !== null ||
    ["connecting", "preparing", "connected", "reconnecting"].includes(controller.state);
}

function localModelChoiceIsValid(): boolean {
  const catalog = localModelCatalog;
  if (catalog === null || catalog.state !== "configuring") return false;
  const model = catalog.models.find((item) => item.model === localModelSelect.value);
  const requested = localModelContextInput.value === "" ? NaN : localModelContextInput.valueAsNumber;
  return model !== undefined && Number.isSafeInteger(requested) &&
    requested >= catalog.minimumContextTokens && requested <= catalog.maximumContextTokens &&
    (model.advertisedContextTokens === null || requested <= model.advertisedContextTokens);
}

function localModelAllowsConnection(): boolean {
  if (localModelReplacementUnconfirmed) return false;
  if (localModelDiscoveryState === "disabled") return true;
  if (localModelDiscoveryState !== "ready" || localModelCatalog === null) return false;
  if (localModelCatalog.state === "prepared") return localModelCatalog.selection !== null;
  if (localModelCatalog.state !== "configuring") return false;
  return localModelChoiceIsValid();
}

function renderLocalModelPicker(): void {
  const catalog = localModelCatalog;
  const frozen = catalog?.state === "prepared" && catalog.selection !== null;
  const unavailable = localModelDiscoveryState === "disabled";
  if (existingModelControls !== null) {
    existingModelControls.hidden = selectableModels === null ||
      (localModelDiscoveryState === "ready" && catalog !== null);
  }
  const lifecycleLocked = localModelLifecycleIsLocked();
  const controlsDisabled = catalog === null || catalog.state !== "configuring" ||
    localModelDiscoveryPending || localModelPreparationPending || frozen || lifecycleLocked;
  localModelPicker.hidden = unavailable;
  localModelOptions.hidden = catalog === null;
  localModelOptions.disabled = controlsDisabled;
  localModelSelect.disabled = controlsDisabled;
  localModelContextInput.disabled = controlsDisabled;
  localModelRetry.hidden = !localModelReplacementUnconfirmed &&
    localModelDiscoveryState !== "error" && catalog?.state !== "preparing";
  localModelRetry.disabled = localModelDiscoveryPending || localModelLifecycleIsLocked();
  localModelChange.hidden = localModelPrevious === null && catalog?.state !== "prepared";
  localModelChange.disabled = lifecycleLocked || localModelDiscoveryPending || localModelPreparationPending ||
    (!stableLaunch && capability === null);
  localModelChange.textContent = localModelPrevious === null ? "Change model or context" : "Cancel change";
  localModelPicker.dataset.ready = localModelDiscoveryState === "loading" || localModelDiscoveryPending
    ? "false" : "true";

  const selected = catalog?.models.find((item) => item.model === localModelSelect.value) ?? null;
  const selection = catalog?.selection ?? null;
  localModelAdvertised.textContent = localModelCapacity(
    selection?.advertisedContextTokens ?? selected?.advertisedContextTokens ?? null,
  );
  localModelRequested.textContent = selection === null
    ? localModelCapacity(localModelContextInput.value === "" ? null : localModelContextInput.valueAsNumber)
    : localModelCapacity(selection.requestedContextTokens);
  localModelEffective.textContent = selection === null || selection.effectiveContextTokens === null
    ? "Not reported by runtime"
    : localModelCapacity(selection.effectiveContextTokens);

  if (localModelDiscoveryState === "loading") {
    localModelSelectionState.textContent = "Checking local model availability on this host…";
    localModelBudgetNote.textContent = "Choose a model and context before connecting.";
  } else if (localModelDiscoveryState === "error") {
    localModelSelectionState.textContent = localModelReplacementUnconfirmed
      ? "The replacement could not be confirmed. Restart the host before reconnecting."
      : localModelDiscoveryError === null
      ? "Local model discovery failed. Retry before connecting."
      : `Local model discovery failed. ${localModelDiscoveryError} Retry before connecting.`;
    localModelBudgetNote.textContent = "The host did not confirm whether local model selection is available.";
    localModelSelectionState.dataset.state = "error";
  } else if (catalog?.state === "preparing") {
    localModelSelectionState.textContent = "Local model preparation is already in progress. Refresh host status before connecting.";
    localModelBudgetNote.textContent = "The host has not confirmed a frozen selection yet.";
    delete localModelSelectionState.dataset.state;
  } else if (localModelReplacementUnconfirmed && !localModelPreparationPending) {
    localModelSelectionState.textContent = "Refresh host status to confirm the replacement before connecting.";
    localModelBudgetNote.textContent = "The previous selection is not a readiness guarantee after replacement was requested.";
    delete localModelSelectionState.dataset.state;
  } else if (frozen && selection !== null) {
    localModelSelectionState.textContent = "Model prepared. Disconnect the session before changing model or context.";
    localModelBudgetNote.textContent = "A changed choice must pass preparation before connecting again.";
    localModelSelectionState.dataset.state = "ready";
  } else if (catalog?.models.length === 0) {
    localModelSelectionState.textContent = "No installed local models were found.";
    localModelBudgetNote.textContent = "Restart the host after installing a local model.";
    localModelSelectionState.dataset.state = "error";
  } else if (localModelPreparationPending) {
    localModelSelectionState.textContent = "Checking readiness and preparing the local model before connecting…";
    localModelBudgetNote.textContent = "This preparation has a separate bounded wait; no session starts until it succeeds.";
    delete localModelSelectionState.dataset.state;
  } else if (localModelPreparationError !== null) {
    localModelSelectionState.textContent = `Local model preparation failed (${localModelPreparationError}). Retry readiness, or restart the host if installed models changed.`;
    localModelBudgetNote.textContent = "No session was started; the host selection remains unchanged unless preparation succeeded.";
    localModelSelectionState.dataset.state = "error";
  } else if (catalog !== null) {
    localModelSelectionState.textContent = "Choose a model and context before connecting.";
    const model = catalog.models.find((item) => item.model === localModelSelect.value);
    if (model === undefined) {
      localModelBudgetNote.textContent = catalog.defaultModel === null
        ? "Choose an installed local model and enter the requested context."
        : "Choose an installed local model before connecting.";
    } else if (model.advertisedContextTokens === null) {
      localModelBudgetNote.textContent = "Advertised capacity is unknown; enter an explicit requested context between 2,048 and 262,144 tokens.";
    } else if (catalog.defaultRequestedContextTokens > model.advertisedContextTokens) {
      localModelBudgetNote.textContent = `The 16,384-token host default exceeds this model's advertised maximum; enter a valid smaller value.`;
    } else {
      localModelBudgetNote.textContent = `Host default: ${catalog.defaultRequestedContextTokens.toLocaleString("en-US")} tokens. Change it if needed.`;
    }
    delete localModelSelectionState.dataset.state;
  }
  renderSessionToggle();
}

function populateLocalModelPicker(catalog: LocalModelCatalog): void {
  const placeholder = new Option(catalog.models.length === 0 ? "No installed models" : "Select a model", "");
  localModelSelect.replaceChildren(placeholder, ...catalog.models.map((model) => {
    const option = new Option(model.model, model.model);
    return option;
  }));
  const initialModel = catalog.selection?.model ?? catalog.defaultModel;
  localModelSelect.value = initialModel ?? "";
  if (catalog.selection !== null) {
    localModelContextInput.value = String(catalog.selection.requestedContextTokens);
  } else {
    const selected = catalog.models.find((item) => item.model === localModelSelect.value);
    localModelContextInput.value = selected?.advertisedContextTokens !== null &&
      selected !== undefined && catalog.defaultRequestedContextTokens <= selected.advertisedContextTokens
      ? String(catalog.defaultRequestedContextTokens) : "";
  }
  renderLocalModelPicker();
}

function localModelAuthorization(): HeadersInit | undefined {
  return capability === null ? undefined : authorization(capability);
}

async function discoverLocalModelSelection(): Promise<void> {
  localModelDiscoveryAbort?.abort();
  const abort = new AbortController();
  localModelDiscoveryAbort = abort;
  const generation = ++localModelDiscoveryGeneration;
  localModelDiscoveryPending = true;
  localModelDiscoveryState = "loading";
  localModelPreparationError = null;
  localModelDiscoveryError = null;
  renderLocalModelPicker();
  let accepted = false;
  try {
    const response = await fetchLocalModelRequest("/api/v1/local-models", {
      method: "POST",
      headers: localModelAuthorization(),
      body: null,
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    }, LOCAL_MODEL_METADATA_TIMEOUT_MS, abort.signal);
    if (!response.ok) throw new ConnectionRequestRejected(response.status);
    const availability = parseLocalModelCatalog(await response.json());
    if (generation !== localModelDiscoveryGeneration || abort.signal.aborted) return;
    accepted = true;
    localModelReplacementUnconfirmed = false;
    if (!availability.available) {
      localModelCatalog = null;
      localModelDiscoveryState = "disabled";
    } else {
      localModelCatalog = availability;
      localModelDiscoveryState = "ready";
      populateLocalModelPicker(availability);
    }
  } catch (error) {
    if (generation !== localModelDiscoveryGeneration || abort.signal.aborted) return;
    localModelCatalog = null;
    localModelDiscoveryState = "error";
    const failure = connectionFailureCategory(error);
    localModelDiscoveryError = failure === "authorization-refused"
      ? "Host refused the request (403)."
      : failure === "service-unavailable"
        ? "Host refused the request (503)."
        : failure === "request-timed-out"
          ? "Host request timed out (408)."
          : failure === "request-refused"
            ? "Host refused the request."
            : "Host request failed.";
    if (!(error instanceof LocalModelProtocolError)) {
      console.info(`[local-model-selection-refusal] ${JSON.stringify({ category: failure })}`);
    }
  } finally {
    if (generation === localModelDiscoveryGeneration) {
      localModelDiscoveryPending = false;
      localModelDiscoveryAbort = null;
      if (!accepted && localModelDiscoveryState === "loading") localModelDiscoveryState = "error";
      renderLocalModelPicker();
    }
  }
}

async function prepareLocalModelSelection(
  signal: AbortSignal,
  connectGeneration: object,
): Promise<void> {
  const catalog = localModelCatalog;
  if (catalog === null || catalog.state !== "configuring") {
    throw new Error("Local model catalog is not ready for preparation");
  }
  const request = localModelPreparationFor(
    catalog,
    localModelSelect.value,
    localModelContextInput.value === "" ? null : localModelContextInput.valueAsNumber,
  );
  localModelPreparationPending = true;
  if (localModelPrevious !== null) {
    // Once replacement is requested, Cancel cannot restore a cached readiness claim.
    localModelPrevious = null;
    localModelReplacementUnconfirmed = true;
  }
  localModelPreparationError = null;
  renderLocalModelPicker();
  try {
    const response = await fetchLocalModelRequest("/api/v1/local-model-prepare", {
      method: "POST",
      headers: { ...localModelAuthorization(), "Content-Type": "application/json" },
      body: JSON.stringify(request),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    }, LOCAL_MODEL_PREPARATION_TIMEOUT_MS, signal);
    if (!response.ok) throw new ConnectionRequestRejected(response.status);
    const prepared = parseLocalModelPreparation(await response.json(), request, catalog);
    if (signal.aborted || !lifecycleAuthority.owns(connectGeneration)) {
      throw new Error("Local model preparation was superseded");
    }
    localModelCatalog = { ...catalog, state: "prepared", selection: prepared };
    localModelPrevious = null;
    localModelReplacementUnconfirmed = false;
  } finally {
    localModelPreparationPending = false;
    renderLocalModelPicker();
  }
}

class SessionRebindRejected extends ConnectionRequestRejected {}

async function connectionFetch(
  input: RequestInfo | URL,
  init: RequestInit,
  parentSignal: AbortSignal | undefined,
  timeoutMs = connectionRequestTimeoutMs,
): Promise<Response> {
  const request = new AbortController();
  const abort = (): void => request.abort();
  if (parentSignal?.aborted) abort();
  else parentSignal?.addEventListener("abort", abort, { once: true });
  const timeout = window.setTimeout(abort, timeoutMs);
  try {
    return await fetch(input, { ...init, signal: request.signal });
  } finally {
    window.clearTimeout(timeout);
    parentSignal?.removeEventListener("abort", abort);
  }
}

function tabStorage(): Storage | null {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

// Every new credential passes here, so the tab remembers the session's current identity.
// Clearing the in-memory credential never forgets it: only a definitive verdict does (the
// stop that succeeded, or a rebind answered 403 or 409).
function setCredential(value: BootstrapCredential | null): void {
  invalidateTypedSubmissions();
  credential = value;
  taskProposalControls.refresh();
  for (const view of taskCardViews.values()) view.cancellation.refresh();
  if (stableLaunch && value !== null) {
    rememberSession(sessionRecoveryStorage, { identity: value.participantIdentity, requestId: null });
  }
}

async function bootstrapOrReload(
  signal: AbortSignal,
  onStage: (stage: ConnectionFailureStage) => void,
): Promise<BootstrapCredential> {
  if (!stableLaunch) return bootstrap(signal);
  let reloaded = false;
  const result = await reloadOrBootstrap({
    storage: sessionRecoveryStorage,
    newRequestId: () => `rebind_${crypto.randomUUID()}`,
    rebind: async (path, body) => {
      onStage("rebind");
      const response = await connectionFetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        cache: "no-store",
        credentials: "omit",
        referrerPolicy: "no-referrer",
      }, signal);
      reloaded = response.ok;
      return response;
    },
    bootstrap: () => {
      onStage("bootstrap");
      return bootstrap(signal);
    },
    parse: parseBootstrapCredential,
  });
  if (reloaded) addMarker("session_reloaded");
  return result;
}

async function bootstrap(signal: AbortSignal): Promise<BootstrapCredential> {
  const request = bootstrapRequestParameters(stableLaunch, capability);
  const selection = localModelCatalog?.selection ?? null;
  const headers = request.bearer === null ? {} : authorization(request.bearer);
  const response = await connectionFetch(request.path, {
    method: "POST",
    headers: selection === null ? headers : { ...headers, "Content-Type": "application/json" },
    body: selection === null ? null : JSON.stringify({ version: 1, localModelSelection: selection }),
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  }, signal);
  capability = null;
  if (!response.ok) {
    throw new ConnectionRequestRejected(response.status);
  }
  return parseBootstrapCredential(await response.json());
}

function clearCredentialRefresh(): void {
  if (credentialRefreshTimer !== null) {
    window.clearTimeout(credentialRefreshTimer);
    credentialRefreshTimer = null;
  }
}

function scheduleCredentialRefresh(activeCredential: BootstrapCredential): void {
  clearCredentialRefresh();
  const delayMs = Math.max(10_000, activeCredential.expiresInSeconds * 500);
  credentialRefreshTimer = window.setTimeout(() => {
    void refreshCredential().catch(() => {
      if (!canCommitCredentialRefresh(activeCredential, credential, controller.state)) return;
      addMarker("credential_refresh_failed");
      void disconnectLocal();
    });
  }, delayMs);
}

function nextMediaIncarnation(): number {
  if (mediaIncarnation >= Number.MAX_SAFE_INTEGER) {
    throw new Error("media incarnation authority is exhausted");
  }
  mediaIncarnation += 1;
  return mediaIncarnation;
}

async function announceMediaActivation(
  activeCredential: BootstrapCredential,
  incarnation: number,
  signal?: AbortSignal,
): Promise<void> {
  const response = await connectionFetch(
    "/api/v1/media",
    {
      method: "POST",
      headers: {
        ...authorization(activeCredential.token),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ mediaIncarnation: incarnation }),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    },
    signal,
    stopRequestTimeoutMs,
  );
  if (!response.ok) throw new ConnectionRequestRejected(response.status);
}

async function refreshCredential(): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) return;
  const response = await fetch("/api/v1/refresh", {
    method: "POST",
    headers: authorization(activeCredential.token),
    body: null,
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw new Error("credential refresh rejected");
  const refreshed = parseBootstrapCredential(await response.json());
  if (!canCommitCredentialRefresh(activeCredential, credential, controller.state)) return;
  if (
    refreshed.participantIdentity !== activeCredential.participantIdentity ||
    refreshed.workerIdentity !== activeCredential.workerIdentity ||
    refreshed.roomName !== activeCredential.roomName ||
    refreshed.url !== activeCredential.url
  ) {
    throw new Error("credential refresh changed session authority");
  }
  setCredential(refreshed);
  addMarker("credential_refreshed");
  scheduleCredentialRefresh(refreshed);
}

async function rebindBrowserCredential(
  activeCredential: BootstrapCredential,
  signal: AbortSignal,
  requestId: string,
): Promise<BootstrapCredential> {
  const request = rebindRequestParameters(stableLaunch, activeCredential, requestId);
  const headers =
    request.bearer === null
      ? { "Content-Type": "application/json" }
      : {
          ...authorization(request.bearer),
          "Content-Type": "application/json",
        };
  const response = await connectionFetch(request.path, {
    method: "POST",
    headers,
    body: request.body,
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  }, signal);
  if (!response.ok) throw new SessionRebindRejected(response.status);
  return reboundCredential(
    activeCredential,
    parseBootstrapCredential(await response.json()),
  );
}

async function projectionResyncBrowserCredential(
  activeCredential: BootstrapCredential,
  signal: AbortSignal,
): Promise<BootstrapCredential> {
  if (projectionResyncAttempted) {
    throw new Error("public event projection resync was already attempted");
  }
  projectionResyncAttempted = true;
  const response = await connectionFetch("/api/v1/projection-resync", {
    method: "POST",
    headers: authorization(activeCredential.token),
    body: null,
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  }, signal);
  if (!response.ok) throw new ConnectionRequestRejected(response.status);
  const replacement = parseBootstrapCredential(await response.json());
  if (replacement.participantIdentity === activeCredential.participantIdentity) {
    throw new Error("public event projection resync did not rotate credential authority");
  }
  return replacement;
}

async function recoverProjectionResync(signal: AbortSignal): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) throw new Error("active credential is unavailable");
  const recoveryGeneration = lifecycleAuthority.issue();
  const observedStopVersion = sessionStopVersion;
  let superseded = false;
  try {
    const replacement = await projectionResyncBrowserCredential(activeCredential, signal);
    if (signal.aborted || sessionStopVersion !== observedStopVersion) {
      superseded = true;
      return;
    }
    setCredential(replacement);
    pendingRebindRequestId = null;
    clearCredentialRefresh();
    eventSequence = 0;
    resetSessionInputAuthority();
    if (eventPolling?.signal === signal) eventPolling = null;
    addMarker("event_projection_resynced");
    await disconnectLocal();
    if (!lifecycleAuthority.owns(recoveryGeneration)) {
      superseded = true;
      return;
    }
    if (
      signal.aborted ||
      sessionStopVersion !== observedStopVersion ||
      controller.state !== "disconnected"
    ) {
      return;
    }
    await connect(true);
  } finally {
    if (superseded) recordSupersededRecovery("projection");
  }
}

function resetSessionInputAuthority(): void {
  taskProposalControls.reset();
  inputSequence = 0;
  approvalController.reset();
  resetBindingInputAuthority();
}

function resetBindingInputAuthority(): void {
  microphoneProcessingEvidence = null;
  evidenceControls.reset();
  searchEgressControls.reset();
}

async function submitAudioDiagnostic(
  activeRoom: Room,
  activeTrack: RemoteTrack,
  render: RenderTimingRecord,
): Promise<void> {
  await audioDiagnosticQueue.run(async () => {
    const activeCredential = credential;
    const capture = microphoneProcessingEvidence;
    if (
      activeCredential === null ||
      capture === null ||
      activeMicrophoneTrack !== capture.track ||
      room !== activeRoom ||
      activeRemoteTrack !== activeTrack ||
      remoteAudio.dataset.streamId !== render.streamId
    ) {
      return;
    }
    const request: RequestInit = {
      method: "POST",
      headers: {
        ...authorization(activeCredential.token),
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        version: 1,
        streamId: render.streamId,
        supported: capture.value.supported,
        applied: capture.value.applied,
        render: {
          subscribedToAttachMs: render.subscribedToAttachMs,
          attachToPlayingMs: render.attachToPlayingMs,
          playingToAdvanceMs: render.playingToAdvanceMs,
        },
      }),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    };
    let accepted = false;
    for (let attempt = 0; attempt < 2 && !accepted; attempt += 1) {
      try {
        accepted = (await fetch("/api/v1/audio-diagnostic", request)).ok;
      } catch {
        if (attempt === 1) throw new Error("audio diagnostic delivery failed");
      }
    }
    if (!accepted) throw new Error("audio diagnostic rejected");
  });
}

function recordReceiveStatsDisposition(): void {
  let disposition: string;
  try {
    disposition = receiveStatsSampler.publicationDelivered(receiveStatsContext());
  } catch {
    disposition = "invalid-context";
  }
  if (disposition !== "sampled" && disposition !== "ignored") {
    addMarker(`receive_stats_${disposition.replace("-", "_")}`);
  }
}

function receiveStatsContext(): ReceiveStatsContext {
  const now = performance.now();
  // livekit-client 2.22 keeps the webAudioMix context private; read its state defensively.
  const mixing = (activeRemoteTrack as unknown as { audioContext?: { state?: unknown } } | null)
    ?.audioContext;
  return {
    duckActive: provisionalSpeechYieldController.attenuated,
    audioContext: audioContextStateName(mixing?.state),
    pageUptimeS: now / 1_000,
    roomUptimeS: roomStartedAt === null ? -1 : (now - roomStartedAt) / 1_000,
  };
}

async function submitReceiveStatsSample(sample: ReceiveStatsSample): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) return;
  await fetch("/api/v1/audio-diagnostic", {
    method: "POST",
    headers: {
      ...authorization(activeCredential.token),
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ version: 1, receive: sample }),
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
    signal: AbortSignal.timeout(5_000),
  });
}

function recordSupersededRecovery(stage: ConnectionFailureStage): void {
  console.info(`[connection-recovery] ${JSON.stringify({ stage, category: "superseded" })}`);
}

async function handleWorkerDeparture(activeRoom: Room, participant: RemoteParticipant): Promise<void> {
  let refused: ConnectionFailure | null = null;
  let superseded = false;
  let ignored = false;
  try {
    if (
      room !== activeRoom ||
      participant.identity !== credential?.workerIdentity ||
      !admittedRooms.has(activeRoom)
    ) {
      ignored = true;
      return;
    }
    const departureGeneration = lifecycleAuthority.issue();
    await disconnectLocal();
    // A user stop or a newer connection owns its own outcome.
    if (!lifecycleAuthority.owns(departureGeneration)) {
      superseded = true;
      return;
    }
    refused = { stage: "worker", category: "request-failed" };
    connectionFailure = refused;
    renderConnectionPresentation();
    addMarker("speech_worker_disconnected");
  } finally {
    if (refused !== null) console.info(`[connection-recovery] ${JSON.stringify(refused)}`);
    if (superseded) recordSupersededRecovery("worker");
    if (ignored) console.info(`[connection-recovery] ${JSON.stringify({ stage: "worker", category: "irrelevant-departure" })}`);
  }
}

function bindRoomEvents(activeRoom: Room): void {
  activeRoom.on(RoomEvent.ParticipantDisconnected, (participant: RemoteParticipant) => {
    void handleWorkerDeparture(activeRoom, participant);
  });
  activeRoom.on(RoomEvent.ConnectionStateChanged, (state: ConnectionState) => {
    if (room !== activeRoom) return;
    if (terminalDisconnectIsAuthoritative(state, admittedRooms.has(activeRoom))) {
      addMarker("media_terminally_disconnected");
      void recoverTerminalMediaDisconnect();
      return;
    }
    if (
      state === ConnectionState.Reconnecting &&
      (controller.state === "connected" || controller.state === "preparing")
    ) {
      microphoneVerificationGeneration += 1;
      voicePathState = "waiting";
      clearVoicePathReadinessTimer();
      microphoneReadinessAuthority.invalidate();
      microphoneEnumerationAuthority.invalidate();
      microphoneReady = null;
      invalidateTypedSubmissions();
      controller.reconnecting();
      addMarker("media_reconnecting");
    } else if (
      state === ConnectionState.Connected &&
      controller.state === "reconnecting" &&
      connectionAttempt === null
    ) {
      const verificationGeneration = microphoneVerificationGeneration;
      const observedStopVersion = sessionStopVersion;
      microphoneReady = null;
      controller.preparingMicrophone();
      void reconnectMicrophoneQueue
        .run(() => reverifyMicrophoneAfterNativeReconnect(activeRoom, verificationGeneration))
        .catch(() => {
          addMarker("microphone_reverification_failed");
          if (
            sessionStopVersion === observedStopVersion &&
            connectionAttempt === null &&
            canCommitMicrophoneVerification(
              verificationGeneration,
              microphoneVerificationGeneration,
              activeRoom,
              room,
              controller.state,
            )
          ) {
            void disconnectLocal();
          }
        });
    }
  });
  activeRoom.on(
    RoomEvent.TrackSubscribed,
    (
      track: RemoteTrack,
      publication: RemoteTrackPublication,
      participant: RemoteParticipant,
    ) => {
      const activeCredential = credential;
      if (
        room !== activeRoom ||
        activeCredential === null ||
        !authorizeRemoteAudio(
          activeCredential.workerIdentity,
          participant.identity,
          publication.source === Track.Source.Microphone,
          track.kind === Track.Kind.Audio,
        )
      ) {
        return;
      }
      const streamId = publication.trackName;
      if (typeof streamId !== "string" || streamId.length < 1 || streamId.length > 128) return;
      let renderTiming: RenderTimingTelemetry | null = null;
      try {
        renderTiming = new RenderTimingTelemetry(streamId, performance.now());
      } catch {
        addMarker("audio_diagnostic_stream_unsupported");
      }
      stopKaraoke();
      if (activeRemoteTrack !== null && activeRemoteTrack !== track) {
        setSpeechRendererVolume(1);
        activeRemoteTrack = replaceRemoteAudio(activeRemoteTrack, track, remoteAudio);
      } else {
        activeRemoteTrack = track;
      }
      remoteAudio.dataset.streamId = streamId;
      reconcileProvisionalSpeechAuthority(speechTimings.get(streamId) ?? null);
      setSpeechRendererVolume(
        locallySilencedSpeech !== null
          ? 0
          : provisionalSpeechYieldController.attenuated
            ? provisionalSpeechVolume
            : 1,
      );
      streamMediaStarts.attach(streamId, remoteAudio.currentTime);
      let playbackPlaying = false;
      let firstAdvanceAt: number | null = null;
      const maybeSubmitTiming = (): void => {
        if (renderTiming === null || !playbackPlaying || firstAdvanceAt === null) return;
        try {
          const record = renderTiming.advanced(firstAdvanceAt);
          if (record === null) return;
          void submitAudioDiagnostic(activeRoom, track, record).catch(() => {
            addMarker("audio_diagnostic_failed");
          });
        } catch {
          renderTiming = null;
          addMarker("audio_diagnostic_timing_invalid");
        }
      };
      const playbackStarted = (): void => {
        if (remoteAudio.dataset.streamId !== streamId) return;
        streamMediaStarts.resolvePlaying(streamId, remoteAudio.currentTime);
        try {
          renderTiming?.playing(performance.now());
        } catch {
          renderTiming = null;
          addMarker("audio_diagnostic_timing_invalid");
        }
        playbackPlaying = true;
        if (microphoneSignalMonitor.isActive) beginProvisionalSpeechYield();
        maybeSubmitTiming();
        maybeStartKaraoke(streamId);
      };
      const observePlayback = (): void => {
        if (remoteAudio.dataset.streamId !== streamId) return;
        if (streamMediaStarts.observeStream(streamId, remoteAudio.currentTime) === undefined) {
          window.requestAnimationFrame(observePlayback);
          return;
        }
        firstAdvanceAt = performance.now();
        maybeSubmitTiming();
        maybeStartKaraoke(streamId);
      };
      remoteAudio.addEventListener("playing", playbackStarted, { once: true });
      track.attach(remoteAudio);
      setSpeechRendererEnabled(locallySilencedSpeech === null);
      setSpeechRendererVolume(
        locallySilencedSpeech !== null
          ? 0
          : provisionalSpeechYieldController.attenuated
            ? provisionalSpeechVolume
            : 1,
      );
      try {
        renderTiming?.attached(performance.now());
      } catch {
        renderTiming = null;
        addMarker("audio_diagnostic_timing_invalid");
      }
      window.requestAnimationFrame(observePlayback);
    },
  );
  activeRoom.on(RoomEvent.TrackUnsubscribed, (track: RemoteTrack) => {
    if (!remoteAudioTrackIsCurrent(activeRoom, room, track, activeRemoteTrack)) return;
    activeRemoteTrack = releaseRemoteAudio(track, remoteAudio);
    resetSpeechYield();
    stopKaraoke();
  });
}

async function cleanupMicrophoneTrack(
  activeRoom: Room,
  localTrack: LocalTrack,
): Promise<void> {
  if (microphoneProcessingEvidence?.track === localTrack) {
    microphoneProcessingEvidence = null;
  }
  try {
    localTrack.stop();
  } catch {
    addMarker("microphone_stop_failed");
  }
  try {
    await activeRoom.localParticipant.unpublishTrack(localTrack);
  } catch {
    addMarker("microphone_unpublish_failed");
  }
}

async function enableSelectedMicrophone(
  activeRoom: Room,
  incarnation: number,
): Promise<LocalTrack | null> {
  const selected = microphoneSelect.value;
  let localTrack: LocalTrack | undefined;
  try {
    const publication = await activeRoom.localParticipant.setMicrophoneEnabled(
      true,
      microphoneCaptureOptions(selected),
      { name: `microphone-${incarnation}` },
    );
    localTrack = publication?.track;
    const settings = localTrack?.getSourceTrackSettings();
    let processingEvidence: MicrophoneProcessingTelemetry | null = null;
    if (settings !== undefined) {
      try {
        processingEvidence = microphoneProcessingTelemetry(
          navigator.mediaDevices.getSupportedConstraints(),
          settings,
        );
      } catch {
        addMarker("microphone_processing_diagnostic_unavailable");
      }
    }
    if (
      localTrack === undefined ||
      settings === undefined ||
      microphoneProcessingDisposition(settings) !== "aec-only"
    ) {
      throw new Error("browser did not apply required AEC-only microphone processing");
    }
    if (processingEvidence !== null) {
      microphoneProcessingEvidence = { track: localTrack, value: processingEvidence };
    }
    addMarker("microphone_aec_only_applied");
    addMarker("microphone_published");
    if (userMicrophoneMuted) await localTrack.mute();
    void loadMicrophones();
    return localTrack;
  } catch {
    if (localTrack !== undefined) await cleanupMicrophoneTrack(activeRoom, localTrack);
    addMarker("microphone_unavailable_typed_only");
    return null;
  }
}

function commitMicrophoneTrack(
  activeRoom: Room,
  track: LocalTrack | null,
  incarnation: number,
): void {
  microphoneReady = track !== null;
  if (track !== null) {
    activeMicrophoneTrack = track;
    microphoneReadinessAuthority.activate(activeRoom, track, incarnation);
    attachMicrophoneSignalMonitor(track);
    renderMicrophoneMute();
  } else {
    activeMicrophoneTrack = null;
    microphoneReadinessAuthority.invalidate();
    microphoneSignalMonitor.stop();
    clearVoicePathReadinessTimer();
  }
}

async function reverifyMicrophoneAfterNativeReconnect(
  activeRoom: Room,
  verificationGeneration: number,
): Promise<void> {
  if (
    !canCommitMicrophoneVerification(
      verificationGeneration,
      microphoneVerificationGeneration,
      activeRoom,
      room,
      controller.state,
    )
  ) {
    return;
  }
  const activeCredential = credential;
  if (activeCredential === null) throw new Error("active credential is unavailable");
  const existingMicrophone = activeMicrophoneTrack;
  const existingMicrophoneIsLive =
    existingMicrophone !== null && existingMicrophone.mediaStreamTrack.readyState === "live";
  if (existingMicrophone !== null && !existingMicrophoneIsLive) {
    activeMicrophoneTrack = null;
    microphoneReadinessAuthority.invalidate();
    microphoneSignalMonitor.stop();
  }
  let incarnation = mediaIncarnation;
  const activation = await settleReconnectedMicrophone(
    existingMicrophone,
    () => existingMicrophoneIsLive,
    async () => {
      incarnation = nextMediaIncarnation();
      return enableSelectedMicrophone(activeRoom, incarnation);
    },
    (candidate) => cleanupMicrophoneTrack(activeRoom, candidate),
  );
  const reusedMicrophone = activation !== null && activation === existingMicrophone;
  const settled = await settleMicrophoneVerification(
    canCommitMicrophoneVerification(
      verificationGeneration,
      microphoneVerificationGeneration,
      activeRoom,
      room,
      controller.state,
    ),
    activation,
    async (staleTrack) => {
      if (staleTrack !== null) await cleanupMicrophoneTrack(activeRoom, staleTrack);
    },
  );
  if (!settled.committed) return;
  const authoritativeTrack =
    reusedMicrophone && settled.value !== null
      ? await enforceMicrophoneMuteAuthority(
          settled.value,
          userMicrophoneMuted,
          async (track, shouldMute) => {
            if (shouldMute) await track.mute();
            else await track.unmute();
          },
          (track) => cleanupMicrophoneTrack(activeRoom, track),
        )
      : settled.value;
  const selectedMicrophoneReady = authoritativeTrack !== null;
  commitMicrophoneTrack(activeRoom, authoritativeTrack, incarnation);
  const mediaCommitted = await settleMediaActivation(
    announceMediaActivation(activeCredential, incarnation),
    () =>
      canCommitMicrophoneVerification(
        verificationGeneration,
        microphoneVerificationGeneration,
        activeRoom,
        room,
        controller.state,
      ),
    async () => {
      if (authoritativeTrack !== null) {
        await cleanupMicrophoneTrack(activeRoom, authoritativeTrack);
      }
    },
  );
  if (!mediaCommitted) return;
  controller.connected();
  void voiceDeleteControls.refresh();
  if (authoritativeTrack !== null) waitForServerVoicePath();
  addMarker("media_reconnected");
  addMarker(selectedMicrophoneReady ? "voice_input_published" : "typed_input_ready");
}

async function connect(projectionResync = false): Promise<void> {
  if (!localModelAllowsConnection()) {
    addMarker("local_model_selection_required");
    return;
  }
  const connectGeneration = lifecycleAuthority.issue();
  connectionFailure = null;
  clearPartialTranscript();
  prepareMicrophoneSignalMonitor();
  const startingState = controller.state;
  const disconnectedResume = startingState === "disconnected" && credential !== null;
  const errorResume = startingState === "error" && credential !== null;
  const resuming = disconnectedResume || errorResume;
  if (!resuming && credential === null && !stableLaunch && capability === null) {
    addMarker("fresh_launch_required");
    return;
  }
  if (disconnectedResume) {
    controller.beginReconnect();
  } else {
    controller.beginConnect();
    if (errorResume) controller.bootstrapReady();
  }
  if (errorResume) {
    microphoneVerificationGeneration += 1;
    microphoneReadinessAuthority.invalidate();
    activeMicrophoneTrack = null;
    microphoneEnumerationAuthority.invalidate();
    connectionAttempt?.cancel();
    connectionAttempt = null;
    operation?.abort();
    eventPolling?.abort();
    eventPolling = null;
    microphoneSignalMonitor.stop();
    const residualRoom = room;
    activeRemoteTrack = releaseRemoteAudioBeforeRoomInvalidation(
      activeRemoteTrack,
      remoteAudio,
      stopKaraoke,
      () => {
        room = null;
      },
    );
    resetSpeechYield();
    await releaseLocalMedia(residualRoom);
    try {
      const disconnectOperation = residualRoom?.disconnect();
      void Promise.resolve(disconnectOperation).catch(() =>
        addMarker("media_room_disconnect_failed"),
      );
    } catch {
      addMarker("media_room_disconnect_failed");
    }
  }
  const localOperation = new AbortController();
  operation = localOperation;
  const started = performance.now();
  let attemptedRoom: Room | null = null;
  let attempt: ConnectionAttempt<Room> | null = null;
  let sessionReplaced = false;
  let failureStage: ConnectionFailureStage = resuming ? "rebind" : "bootstrap";
  let refused: ConnectionFailure | null = null;
  let superseded = false;
  const commitCredential = (candidate: BootstrapCredential): void => {
    if (!lifecycleAuthority.owns(connectGeneration) || localOperation.signal.aborted) {
      throw new Error("connection superseded");
    }
    setCredential(candidate);
  };
  const retireRejectedCredential = (error: unknown): boolean => {
    if (!(error instanceof SessionRebindRejected) || !reloadRebindIsSettled(error.status)) return false;
    if (!lifecycleAuthority.owns(connectGeneration) || localOperation.signal.aborted) throw error;
    clearCredentialRefresh();
    setCredential(null);
    pendingRebindRequestId = null;
    if (stableLaunch) rememberSession(sessionRecoveryStorage, null);
    return true;
  };
  try {
    if (!resuming && localModelCatalog?.state === "configuring") {
      failureStage = "configuration";
      await prepareLocalModelSelection(localOperation.signal, connectGeneration);
      failureStage = "bootstrap";
    }
    if (resuming) {
      const previousCredential = credential;
      if (previousCredential === null) throw new Error("resume credential is unavailable");
      if (projectionResync) {
        pendingRebindRequestId = null;
        sessionReplaced = true;
        addMarker("event_projection_reconnected", started);
      } else {
        const rebindRequestId =
          pendingRebindRequestId ?? `rebind_${crypto.randomUUID()}`;
        pendingRebindRequestId = rebindRequestId;
        clearCredentialRefresh();
        eventPolling?.abort();
        eventPolling = null;
        try {
          commitCredential(
            await rebindBrowserCredential(
              previousCredential,
              localOperation.signal,
              rebindRequestId,
            ),
          );
          addMarker("session_rebound", started);
        } catch (error) {
          try {
            if (retireRejectedCredential(error)) throw error;
            if (localOperation.signal.aborted) throw error;
            commitCredential(
              await rebindBrowserCredential(
                previousCredential,
                localOperation.signal,
                rebindRequestId,
              ),
            );
            addMarker("session_rebound_after_retry", started);
          } catch (retryError) {
            retireRejectedCredential(retryError);
            if (localOperation.signal.aborted) throw retryError;
            if (!stableLaunch) throw retryError;
            if (
              !(retryError instanceof SessionRebindRejected) ||
              !rebindFailureAllowsFreshBootstrap(retryError.status)
            ) {
              throw retryError;
            }
            failureStage = "bootstrap";
            controller.disconnected();
            controller.beginConnect();
            commitCredential(await bootstrap(localOperation.signal));
            controller.bootstrapReady();
            sessionReplaced = true;
            resetSessionInputAuthority();
            addMarker("session_replaced", started);
          }
        }
        // Ordinary rebind retains the server's input and approval counters.
        // Transfer retained card bindings without changing captured submission owners.
        if (!sessionReplaced) {
          resetBindingInputAuthority();
          for (const view of [...taskCardViews.values(), ...approvalCardViews.values()]) {
            if (view.participantIdentity === previousCredential.participantIdentity) {
              view.participantIdentity = credential!.participantIdentity;
            }
          }
        }
        pendingRebindRequestId = null;
      }
    } else {
      commitCredential(await bootstrapOrReload(localOperation.signal, (stage) => {
        failureStage = stage;
      }));
      pendingRebindRequestId = null;
      resetSessionInputAuthority();
      addMarker("bootstrap_complete", started);
      controller.bootstrapReady();
    }
    const activeCredential = credential;
    if (activeCredential === null) throw new Error("active credential is unavailable");
    await applyOutputStyle(activeCredential, () => lifecycleAuthority.owns(connectGeneration));
    if (!lifecycleAuthority.owns(connectGeneration)) { superseded = true; return; }
    // No SDK disconnect on page leave: it would read as a dropped connection, and the
    // leaving page would rebind, rotating the identity a reloaded tab is about to present.
    const activeRoom = new Room({
      adaptiveStream: true,
      dynacast: true,
      webAudioMix: true,
      disconnectOnPageLeave: false,
    });
    attemptedRoom = activeRoom;
    attempt = new ConnectionAttempt<Room>((obsoleteRoom) => obsoleteRoom.disconnect());
    connectionAttempt = attempt;
    room = activeRoom;
    roomStartedAt = performance.now();
    microphoneEnumerationAuthority.invalidate();
    bindRoomEvents(activeRoom);
    failureStage = "media";
    await activeRoom.connect(activeCredential.url, activeCredential.token, {
      autoSubscribe: true,
    });
    if (!attempt.admit(activeRoom, room)) return;
    admittedRooms.add(activeRoom);
    microphoneReady = null;
    voicePathState = "waiting";
    clearVoicePathReadinessTimer();
    if (!resuming || sessionReplaced) {
      microphoneReadinessAuthority.resetSession();
    }
    controller.preparingMicrophone();
    const verificationGeneration = microphoneVerificationGeneration;
    addMarker(
      sessionReplaced ? "room_replaced" : resuming ? "room_reconnected" : "room_connected",
      started,
    );
    scheduleCredentialRefresh(activeCredential);
    const incarnation = nextMediaIncarnation();
    failureStage = "microphone";
    const activation = await enableSelectedMicrophone(activeRoom, incarnation);
    const settled = await settleMicrophoneVerification(
      attempt.owns(connectionAttempt) &&
        canCommitMicrophoneVerification(
          verificationGeneration,
          microphoneVerificationGeneration,
          activeRoom,
          room,
          controller.state,
        ),
      activation,
      async (staleTrack) => {
        if (staleTrack !== null) await cleanupMicrophoneTrack(activeRoom, staleTrack);
      },
    );
    if (!settled.committed) return;
    const selectedMicrophoneReady = settled.value !== null;
    commitMicrophoneTrack(activeRoom, settled.value, incarnation);
    failureStage = "activation";
    const mediaCommitted = await settleMediaActivation(
      announceMediaActivation(activeCredential, incarnation, localOperation.signal),
      () =>
        attempt !== null &&
        attempt.owns(connectionAttempt) &&
        canCommitMicrophoneVerification(
          verificationGeneration,
          microphoneVerificationGeneration,
          activeRoom,
          room,
          controller.state,
        ),
      async () => {
        if (settled.value !== null) await cleanupMicrophoneTrack(activeRoom, settled.value);
      },
    );
    if (!mediaCommitted) return;
    controller.connected();
    void voiceDeleteControls.refresh();
    if (settled.value !== null) waitForServerVoicePath();
    addMarker(selectedMicrophoneReady ? "voice_input_published" : "typed_input_ready", started);
    if (eventPolling === null) {
      if (!resuming || sessionReplaced) eventSequence = 0;
      eventPollFailurePolicy.recordSuccess();
      eventPolling = new AbortController();
      void pollPublicEvents(eventPolling.signal).catch(() => {
        if (!eventPolling?.signal.aborted) addMarker("event_projection_failed");
      });
    }
    failureStage = "configuration";
    if (!await loadVoiceConfiguration(activeCredential, connectGeneration)) {
      superseded = true;
      return;
    }
    if (!await loadModelConfiguration(activeCredential, connectGeneration)) superseded = true;
  } catch (error) {
    if (attempt !== null && !attempt.owns(connectionAttempt)) {
      await closeLocalRoom(attemptedRoom);
      return;
    }
    if (!lifecycleAuthority.owns(connectGeneration) || localOperation.signal.aborted) {
      superseded = true;
      return;
    }
    if (controller.state === "stopping") return;
    const observedStopVersion = sessionStopVersion;
    const detachedAttemptedRoom = room === attemptedRoom ? null : attemptedRoom;
    await disconnectLocal();
    if (detachedAttemptedRoom !== null) await closeLocalRoom(detachedAttemptedRoom);
    if (!lifecycleAuthority.owns(connectGeneration)) {
      superseded = true;
      return;
    }
    if (sessionStopVersion !== observedStopVersion) return;
    refused = { stage: failureStage, category: connectionFailureCategory(error) };
    connectionFailure = refused;
    const localPreparationFailed = failureStage === "configuration" &&
      credential === null && localModelCatalog?.state === "configuring";
    if (localPreparationFailed) {
      localModelPreparationError = connectionFailureCategory(error);
      if (localModelReplacementUnconfirmed) {
        // An unanswered replacement may have changed the resident allocation.
        // Only the server's current catalog may establish a prepared selection.
        await discoverLocalModelSelection();
      }
      renderLocalModelPicker();
    }
    if (resuming && failureStage !== "bootstrap") {
      controller.disconnected();
      renderConnectionPresentation();
      addMarker("media_reconnect_failed", started);
      return;
    }
    clearCredentialRefresh();
    eventPolling?.abort();
    eventPolling = null;
    setCredential(null);
    if (!localPreparationFailed) capability = null;
    controller.failed();
    addMarker("connection_failed", started);
  } finally {
    if (refused !== null) console.info(`[connection-recovery] ${JSON.stringify(refused)}`);
    if (superseded) recordSupersededRecovery(failureStage);
    if (attempt !== null && attempt.owns(connectionAttempt)) connectionAttempt = null;
    if (operation === localOperation) operation = null;
  }
}

function stopLocalMediaCapture(track: LocalTrack | null): void {
  if (track === null) return;
  try {
    track.stop();
  } catch {
    addMarker("media_track_stop_failed");
  }
  try {
    track.mediaStreamTrack.stop();
  } catch {
    addMarker("media_source_stop_failed");
  }
}

async function releaseLocalMedia(
  activeRoom: Room | null,
  authoritativeTrack: LocalTrack | null = null,
): Promise<void> {
  stopLocalMediaCapture(authoritativeTrack);
  if (activeRoom === null) return;
  const unpublishOperations: Promise<void>[] = [];
  for (const publication of activeRoom.localParticipant.trackPublications.values()) {
    const track = publication.track;
    if (track === undefined) continue;
    stopLocalMediaCapture(track);
    unpublishOperations.push(
      activeRoom.localParticipant.unpublishTrack(track).then(
        () => undefined,
        () => addMarker("media_unpublish_failed"),
      ),
    );
  }
  await Promise.all(unpublishOperations);
}

async function closeLocalRoom(
  activeRoom: Room | null,
  authoritativeTrack: LocalTrack | null = null,
): Promise<void> {
  const cleanupOperations: Promise<void>[] = [
    releaseLocalMedia(activeRoom, authoritativeTrack),
  ];
  if (activeRoom !== null) {
    try {
      cleanupOperations.push(
        Promise.resolve(activeRoom.disconnect()).catch(() =>
          addMarker("media_room_disconnect_failed"),
        ),
      );
    } catch {
      addMarker("media_room_disconnect_failed");
    }
  }
  let releaseTimeout: number | null = null;
  const timeout = new Promise<void>((resolve) => {
    releaseTimeout = window.setTimeout(resolve, localMediaReleaseTimeoutMs);
  });
  const released = Promise.all(cleanupOperations).then(() => undefined);
  if ((await Promise.race([released.then(() => true), timeout.then(() => false)])) === false) {
    addMarker("media_release_timeout");
  }
  if (releaseTimeout !== null) window.clearTimeout(releaseTimeout);
}

async function disconnectLocal(): Promise<void> {
  outputStyleControls.reset();
  const uncertainInputCredential = activeTypedSubmission !== null && !remoteStopRequired &&
    activeTypedSubmission.participantIdentity === credential?.participantIdentity
    ? credential : null;
  invalidateTypedSubmissions();
  if (uncertainInputCredential !== null) retireUncertainInputCredential();
  eventPolling?.abort();
  eventPolling = null;
  microphoneVerificationGeneration += 1;
  voicePathState = "waiting";
  clearVoicePathReadinessTimer();
  microphoneReadinessAuthority.invalidate();
  const authoritativeTrack = activeMicrophoneTrack;
  activeMicrophoneTrack = null;
  microphoneEnumerationAuthority.invalidate();
  connectionAttempt?.cancel();
  connectionAttempt = null;
  operation?.abort();
  microphoneSignalMonitor.stop();
  const activeRoom = room;
  activeRemoteTrack = releaseRemoteAudioBeforeRoomInvalidation(
    activeRemoteTrack,
    remoteAudio,
    stopKaraoke,
    () => {
      room = null;
    },
  );
  resetSpeechYield();
  const cleanup = closeLocalRoom(activeRoom, authoritativeTrack);
  microphoneReady = null;
  if (["connecting", "preparing", "connected", "reconnecting"].includes(controller.state)) {
    controller.disconnected();
  }
  addMarker("media_disconnected");
  // Room and microphone authority have already been released. Await only the captured
  // room's cleanup; a newer connection must not be changed after this await.
  await cleanup;
}

async function recoverTerminalMediaDisconnect(): Promise<void> {
  const recoveryGeneration = lifecycleAuthority.issue();
  const observedStopVersion = sessionStopVersion;
  let superseded = false;
  try {
    await disconnectLocal();
    if (!lifecycleAuthority.owns(recoveryGeneration)) {
      superseded = true;
      return;
    }
    if (
      sessionStopVersion !== observedStopVersion ||
      credential === null ||
      controller.state !== "disconnected"
    ) return;
    addMarker("media_terminal_rebind_started");
    await connect();
  } finally {
    if (superseded) recordSupersededRecovery("media");
  }
}

async function stop(): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) return;
  const rebindRequestId = pendingRebindRequestId;
  lifecycleAuthority.invalidate();
  connectionFailure = null;
  controller.beginStop();
  sessionStopVersion += 1;
  remoteStopRequired = true;
  eventPolling?.abort();
  eventPolling = null;
  await disconnectLocal();
  const stopRequest = new AbortController();
  const stopTimeout = window.setTimeout(() => stopRequest.abort(), stopRequestTimeoutMs);
  let refused: ConnectionFailure | null = null;
  try {
    const response = await fetch("/api/v1/stop", {
      method: "POST",
      headers:
        rebindRequestId === null
          ? authorization(activeCredential.token)
          : {
              ...authorization(activeCredential.token),
              "Content-Type": "application/json",
            },
      body: rebindRequestId === null ? null : JSON.stringify({ requestId: rebindRequestId }),
      cache: "no-store",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal: stopRequest.signal,
    });
    if (!response.ok) throw new ConnectionRequestRejected(response.status);
  } catch (error) {
    refused = { stage: "stop", category: connectionFailureCategory(error) };
    connectionFailure = refused;
    controller.stopFailed(false);
    addMarker("session_stop_failed");
    throw error;
  } finally {
    window.clearTimeout(stopTimeout);
    if (refused !== null) console.info(`[connection-recovery] ${JSON.stringify(refused)}`);
  }
  remoteStopRequired = false;
  pendingRebindRequestId = null;
  interruptActiveAssistantTurn();
  clearCredentialRefresh();
  microphoneSignalMonitor.stop();
  setCredential(null);
  // The remote stop succeeded: the session is gone, so the tab forgets it.
  if (stableLaunch) rememberSession(sessionRecoveryStorage, null);
  capability = null;
  microphoneReady = null;
  userMicrophoneMuted = false;
  microphoneMutePending = false;
  renderMicrophoneMute();
  typedInput.value = "";
  // Media disconnect leaves durable work alive. Preserve exact-card identity
  // for the task state/result replay when the browser next connects.
  speechFields.forEach((field, index) => {
    field.textContent = index % 2 === 0 ? "Awaiting session" : "—";
  });
  selectableModels = null;
  modelSelectionPending = false;
  microphoneReadinessAuthority.resetSession();
  modelSelect.replaceChildren(new Option("Unavailable", ""));
  effortSelect.replaceChildren(new Option("Unavailable", ""));
  modelSelectionState.textContent = "Session stopped.";
  delete modelSelectionState.dataset.state;
  evidenceControls.reset();
  searchEgressControls.reset();
  voiceDeleteControls.reset();
  controller.stopped();
  addMarker("session_stopped");
}

async function submitTyped(text: string): Promise<void> {
  const activeCredential = credential;
  const activeRoom = room;
  const generation = typedSubmissionGeneration;
  let refusal: string | null = null;
  let admitted = false;
  try {
    if (activeCredential === null || activeRoom === null || controller.state !== "connected") {
      refusal = "disconnected";
      throw new Error("input requires a connected session");
    }
    if (typedSubmissionCount >= maxTypedSubmissions) {
      refusal = "capacity";
      throw new Error("input submission capacity exhausted");
    }
    typedSubmissionCount += 1;
    admitted = true;
    const requireCurrent = (): void => {
      if (generation !== typedSubmissionGeneration) {
        refusal = "stale";
        throw new Error("input belongs to a stale connection");
      }
    };
    await typedSubmissionQueue.run(async () => {
      requireCurrent();
      const sequence = inputSequence + 1;
      const abort = new AbortController();
      activeTypedSubmission = { abort, participantIdentity: activeCredential.participantIdentity };
      const timeout = window.setTimeout(() => abort.abort(), stopRequestTimeoutMs);
      try {
        const response = await fetch("/api/v1/input", {
          method: "POST",
          headers: {
            ...authorization(activeCredential.token),
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ sequence, text }),
          cache: "no-store",
          credentials: "omit",
          referrerPolicy: "no-referrer",
          signal: abort.signal,
        });
        requireCurrent();
        if (!response.ok) {
          refusal = "admission-refused";
          throw new Error("typed input rejected");
        }
        inputSequence = sequence;
        projectUserTranscript("typed-admission", text);
        addMarker("typed_input_admitted");
      } catch (error) {
        // HTTP error statuses classify exceptions across dispatch and projection;
        // none proves that the command had no effect. A rotated participant owns
        // a replacement binding, so a late old response cannot retire it.
        if (credential?.participantIdentity === activeCredential.participantIdentity) {
          refusal = "acknowledgment-uncertain";
          await disconnectLocal();
        }
        throw error;
      } finally {
        window.clearTimeout(timeout);
        activeTypedSubmission = null;
      }
    });
  } catch (error) {
    refusal ??= "request-failed";
    throw error;
  } finally {
    if (admitted) typedSubmissionCount -= 1;
    if (refusal !== null) console.info(`[input-control-refusal] ${JSON.stringify({
      kind: "typed-input", category: refusal, pending_count: typedSubmissionCount,
    })}`);
  }
}

function invalidateTypedSubmissions(): void {
  typedSubmissionGeneration = Object.freeze({});
  activeTypedSubmission?.abort.abort();
}

function retireUncertainInputCredential(): void {
  clearCredentialRefresh();
  setCredential(null);
  renderSessionToggle();
  const notice = document.createElement("li");
  notice.dataset.role = "operation";
  notice.dataset.operation = "input-control";
  notice.setAttribute("role", "status");
  notice.textContent = stableLaunch
    ? "Input acknowledgment was lost. Reconnect before sending more input. The previous command may have been admitted."
    : "Input acknowledgment was lost. Open a fresh launch before sending more input. The previous command may have been admitted.";
  admitOperationCard(notice);
}

async function requestVoiceDeleteWire(
  path: "/api/v1/delete-voice-conversation" | "/api/v1/voice-delete-status",
  token: string,
): Promise<unknown> {
  const response = await fetch(path, {
    method: "POST",
    headers: authorization(token),
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw new Error("voice delete request failed");
  return response.json();
}

async function submitEvidenceControl(
  path: "/api/v1/evidence-consent" | "/api/v1/evidence-revoke",
  body: object,
): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) throw new Error("no active credential");
  const response = await fetch(path, {
    method: "POST",
    headers: {
      ...authorization(activeCredential.token),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) {
    if (await isRetryableEvidenceControlTimeout(response, body)) {
      throw new EvidenceControlTimeoutError();
    }
    throw new Error("evidence control rejected");
  }
}

async function submitSearchEgressControl(
  path: "/api/v1/search-egress-consent" | "/api/v1/search-egress-revoke",
  body: object,
): Promise<void> {
  const activeCredential = credential;
  if (activeCredential === null) throw new Error("no active credential");
  const response = await fetch(path, {
    method: "POST",
    headers: {
      ...authorization(activeCredential.token),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (!response.ok) throw new Error("public search consent control rejected");
}

async function isRetryableEvidenceControlTimeout(
  response: Response,
  body: object,
): Promise<boolean> {
  if (response.status !== 503 || !hasExactEvidenceControlSequence(body)) return false;
  let text: string;
  try {
    text = await response.text();
  } catch {
    return false;
  }
  if (new TextEncoder().encode(text).byteLength > 512) return false;
  let payload: unknown;
  try {
    payload = JSON.parse(text);
  } catch {
    return false;
  }
  if (
    typeof payload !== "object" ||
    payload === null ||
    Array.isArray(payload)
  ) {
    return false;
  }
  const record = payload as Record<string, unknown>;
  const keys = Object.keys(record);
  if (
    keys.length !== 3 ||
    !keys.every((key) => key === "captureState" || key === "error" || key === "sequence")
  ) {
    return false;
  }
  const captureState = record.captureState;
  return (
    record.error === "control_timeout" &&
    record.sequence === body.sequence &&
    typeof captureState === "string" &&
    ["idle", "active", "revoked_purging", "purge_failed", "faulted", "unavailable"].includes(
      captureState,
    )
  );
}

function hasExactEvidenceControlSequence(
  value: object,
): value is { readonly sequence: number } {
  if (!("sequence" in value)) return false;
  const sequence = (value as { readonly sequence: unknown }).sequence;
  return typeof sequence === "number" && Number.isSafeInteger(sequence) && sequence > 0;
}

async function submitApproval(
  approvalId: string,
  decision: ApprovalDecision,
): Promise<void> {
  const view = approvalCardViews.get(approvalId);
  if (view === undefined) {
    throw new Error("no approval is actionable");
  }
  const pending = { participantIdentity: credential!.participantIdentity };
  view.pendingDecision = pending;
  renderApprovalCardAuthority(view);
  try {
    await approvalController.submit(approvalId, decision);
    addMarker(`approval_${decision}`);
    if (view.pendingDecision === pending && approvalCardHasAuthority(view)) {
      view.status.textContent = "Decision submitted. Waiting for task update.";
    }
  } catch (error) {
    if (view.pendingDecision === pending) {
      view.pendingDecision = null;
      renderApprovalCardAuthority(view);
      if (approvalCardHasAuthority(view)) view.status.textContent = "Decision failed. Try again.";
    }
    throw error;
  }
}

sessionToggleButton.addEventListener("click", () => {
  const action = sessionTogglePresentation(
    controller.state,
    canStartSession() && localModelAllowsConnection(),
    remoteStopRequired,
  ).action;
  if (action === "connect") {
    void connect();
  } else {
    void stop().catch(() => undefined);
  }
});
stopSpeakingButton.addEventListener("click", () => {
  if (stopSpeakingButton.dataset.action === "resume") {
    void recoverSpeechRenderer();
  } else {
    void requestSpeechYield();
  }
});
const rendererInterrupted = (): void => {
  if (
    !naturalDuplexEnabled ||
    locallySilencedSpeech !== null ||
    currentSpeechTiming() === null
  ) {
    return;
  }
  renderSpeechControl("recover");
  addMarker("speech_renderer_interrupted");
};
remoteAudio.addEventListener("pause", rendererInterrupted);
remoteAudio.addEventListener("stalled", rendererInterrupted);
remoteAudio.addEventListener("error", rendererInterrupted);
muteButton.addEventListener("click", () => void toggleMicrophoneMute());
voiceSelect.addEventListener("change", () => void changeVoice(voiceSelect.value));
localModelSelect.addEventListener("change", () => {
  const catalog = localModelCatalog;
  if (catalog === null || catalog.state !== "configuring") return;
  const model = catalog.models.find((item) => item.model === localModelSelect.value);
  const requested = localModelContextInput.value === "" ? NaN : localModelContextInput.valueAsNumber;
  if (
    model === undefined || model.advertisedContextTokens === null ||
    !Number.isSafeInteger(requested) || requested > model.advertisedContextTokens
  ) {
    localModelContextInput.value = "";
  }
  localModelPreparationError = null;
  renderLocalModelPicker();
});
localModelContextInput.addEventListener("input", () => {
  localModelPreparationError = null;
  renderLocalModelPicker();
});
localModelRetry.addEventListener("click", () => void discoverLocalModelSelection());
localModelChange.addEventListener("click", () => {
  let accepted = false;
  try {
    const catalog = localModelCatalog;
    if (catalog === null || localModelLifecycleIsLocked() || localModelDiscoveryPending ||
      localModelPreparationPending || (!stableLaunch && capability === null) ||
      (localModelPrevious === null && (catalog.state !== "prepared" || catalog.selection === null))) return;
    if (localModelPrevious === null) {
      localModelPrevious = catalog;
      localModelCatalog = { ...catalog, state: "configuring", selection: null };
    } else {
      localModelCatalog = localModelPrevious;
      localModelPrevious = null;
      populateLocalModelPicker(localModelCatalog);
    }
    localModelPreparationError = null;
    accepted = true;
    renderLocalModelPicker();
  } finally {
    if (!accepted) console.info(`[local-model-edit-refusal] ${JSON.stringify({ category: "lifecycle" })}`);
  }
});
modelSelect.addEventListener("change", () => {
  void changeModelConfiguration(modelSelect.value, effortSelect.value);
});
effortSelect.addEventListener("change", () =>
  void changeModelConfiguration(modelSelect.value, effortSelect.value),
);
typedForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = typedInput.value;
  if (text.trim() === "" || text.length > 4096) return;
  sendButton.disabled = true;
  void submitTyped(text)
    .then(() => {
      typedInput.value = "";
    })
    .catch(() => addMarker("typed_input_failed"))
    .finally(() => {
      sendButton.disabled = controller.state !== "connected";
    });
});

try {
  capability = takeOptionalBootstrapCapability(window.location, window.history);
  stableLaunch = capability === null;
  addMarker(capability === null ? "stable_launch_ready" : "launch_capability_loaded");
  renderSessionToggle();
} catch {
  capability = null;
  controller.failed();
  addMarker("fresh_launch_required");
}
void discoverLocalModelSelection();
