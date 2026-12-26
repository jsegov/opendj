import { useCallback, useEffect, useRef, useState } from "react";
import type {
  BakeCuesPreviewDto,
  PttDuckPolicyDto,
  VoiceModeDto,
  VoiceReplyModeDto,
  VoiceSessionStateDto,
  VoiceStatusDto,
} from "../bindings";
import type { OpenDjClient } from "../ipc/client";

interface VoiceToolChip {
  readonly callId: string;
  readonly name: string;
  readonly ok: boolean;
  readonly summary: string;
}

export interface VoiceStateHandle {
  readonly status: VoiceStatusDto | null;
  readonly running: boolean;
  readonly state: VoiceSessionStateDto;
  readonly mode: VoiceModeDto;
  readonly duckPolicy: PttDuckPolicyDto;
  readonly replyMode: VoiceReplyModeDto;
  readonly micLevel: number;
  readonly inputTranscript: string;
  readonly outputTranscript: string;
  readonly toolChips: readonly VoiceToolChip[];
  readonly lastError: string | null;
  readonly missingApiKey: boolean;
  readonly sessionBusy: boolean;
  readonly textTurnBusy: boolean;
  readonly pttHeld: boolean;
  readonly startSession: () => Promise<boolean>;
  readonly stopSession: () => Promise<void>;
  readonly pttDown: () => Promise<void>;
  readonly pttUp: () => Promise<void>;
  readonly setMode: (nextMode: VoiceModeDto) => Promise<void>;
  readonly setDuckPolicy: (nextPolicy: PttDuckPolicyDto) => Promise<void>;
  readonly setReplyMode: (nextReplyMode: VoiceReplyModeDto) => Promise<void>;
  readonly sendTextTurn: (text: string) => Promise<boolean>;
  readonly clearError: () => void;
  readonly refreshStatus: () => Promise<void>;
}

interface UseVoiceStateOptions {
  readonly client: OpenDjClient;
  readonly activePlanId: string | null;
  readonly onBakeConfirmationRequired: (preview: BakeCuesPreviewDto, summary: string) => void;
  readonly onTurnCompleted: () => void;
  readonly setNotice: (message: string) => void;
}

function isMissingApiKeyError(message: string): boolean {
  return /api\s*key|missing.*gemini|credential/i.test(message);
}

export function useVoiceState({
  client,
  activePlanId,
  onBakeConfirmationRequired,
  onTurnCompleted,
  setNotice,
}: UseVoiceStateOptions): VoiceStateHandle {
  const [status, setStatus] = useState<VoiceStatusDto | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [state, setState] = useState<VoiceSessionStateDto>("idle");
  const [mode, setModeState] = useState<VoiceModeDto>("ptt");
  const [duckPolicy, setDuckPolicyState] = useState<PttDuckPolicyDto>("duck_15db");
  const [replyMode, setReplyModeState] = useState<VoiceReplyModeDto>("spoken");
  const [micLevel, setMicLevel] = useState<number>(0);
  const [inputTranscript, setInputTranscript] = useState<string>("");
  const [outputTranscript, setOutputTranscript] = useState<string>("");
  const [toolChips, setToolChips] = useState<readonly VoiceToolChip[]>([]);
  const [lastError, setLastError] = useState<string | null>(null);
  const [missingApiKey, setMissingApiKey] = useState<boolean>(false);
  const [sessionBusy, setSessionBusy] = useState<boolean>(false);
  const [textTurnBusy, setTextTurnBusy] = useState<boolean>(false);
  const [pttHeld, setPttHeld] = useState<boolean>(false);

  const runningRef = useRef<boolean>(running);
  runningRef.current = running;
  const modeRef = useRef<VoiceModeDto>(mode);
  modeRef.current = mode;
  const duckPolicyRef = useRef<PttDuckPolicyDto>(duckPolicy);
  duckPolicyRef.current = duckPolicy;
  const replyModeRef = useRef<VoiceReplyModeDto>(replyMode);
  replyModeRef.current = replyMode;
  const activePlanIdRef = useRef<string | null>(activePlanId);
  activePlanIdRef.current = activePlanId;

  const pttHeldRef = useRef<boolean>(false);
  const pttDownDispatchedRef = useRef<boolean>(false);
  const startPromiseRef = useRef<Promise<boolean> | null>(null);

  const onBakeRef = useRef(onBakeConfirmationRequired);
  onBakeRef.current = onBakeConfirmationRequired;
  const onTurnCompletedRef = useRef(onTurnCompleted);
  onTurnCompletedRef.current = onTurnCompleted;
  const setNoticeRef = useRef(setNotice);
  setNoticeRef.current = setNotice;

  const applyStatusSnapshot = useCallback((snap: VoiceStatusDto): void => {
    setStatus(snap);
    setRunning(snap.running);
    runningRef.current = snap.running;
    setState(snap.state);
    setModeState(snap.mode);
    modeRef.current = snap.mode;
    setDuckPolicyState(snap.duck_policy);
    duckPolicyRef.current = snap.duck_policy;
    setReplyModeState(snap.reply_mode);
    replyModeRef.current = snap.reply_mode;
    setMicLevel(snap.running ? Math.max(0, Math.min(1, snap.mic_level_rms)) : 0);
    if (snap.api_key_configured) {
      setMissingApiKey(false);
    }
    if (snap.last_error !== null) {
      setLastError(snap.last_error);
    }
  }, []);

  const refreshStatus = useCallback(async (): Promise<void> => {
    try {
      const snap = await client.getVoiceStatus();
      applyStatusSnapshot(snap);
    } catch {
      // Non-fatal in isolated environments
    }
  }, [applyStatusSnapshot, client]);

  // Initial status fetch + live VoiceHudEventDto subscription
  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    void client
      .getVoiceStatus()
      .then((snap) => {
        if (active) {
          applyStatusSnapshot(snap);
        }
      })
      .catch(() => {
        // Ignore startup status errors in isolated test harnesses
      });

    void client
      .onVoiceHudEvent((event) => {
        if (!active) return;
        switch (event.kind) {
          case "state_changed":
            setState(event.to);
            if (event.to === "idle") {
              setMicLevel(0);
              if (event.reason === "session_stopped") {
                setRunning(false);
                runningRef.current = false;
              }
            } else {
              setRunning(true);
              runningRef.current = true;
            }
            if (event.to === "ready" || event.to === "listening") {
              setLastError(null);
            }
            break;
          case "mic_level":
            setMicLevel(Math.max(0, Math.min(1, event.rms)));
            break;
          case "input_transcript":
            setInputTranscript(event.text);
            break;
          case "output_transcript":
            setOutputTranscript(event.text);
            break;
          case "tool_called":
            setToolChips((prev) => [
              ...prev.filter((chip) => chip.callId !== event.call_id).slice(-3),
              {
                callId: event.call_id,
                name: event.name,
                ok: event.ok,
                summary: event.summary,
              },
            ]);
            break;
          case "bake_confirmation_required":
            if (event.preview !== null) {
              onBakeRef.current(event.preview, event.summary);
            }
            setNoticeRef.current(event.summary);
            break;
          case "barge_in":
            setOutputTranscript("");
            break;
          case "reply_mode_changed":
            setReplyModeState(event.reply_mode);
            replyModeRef.current = event.reply_mode;
            break;
          case "duck_policy_changed":
            setDuckPolicyState(event.duck_policy);
            duckPolicyRef.current = event.duck_policy;
            break;
          case "mode_changed":
            setModeState(event.mode);
            modeRef.current = event.mode;
            break;
          case "turn_completed":
            setTextTurnBusy(false);
            onTurnCompletedRef.current();
            void client
              .getVoiceStatus()
              .then((snap) => {
                if (active) {
                  setStatus(snap);
                }
              })
              .catch(() => {
                // Ignore transient status refresh error
              });
            break;
          case "idle_closed":
          case "go_away_received":
          case "reconnected":
            void client
              .getVoiceStatus()
              .then((snap) => {
                if (active) {
                  setStatus(snap);
                }
              })
              .catch(() => {
                // Ignore transient status refresh error
              });
            break;
          case "error":
            setLastError(event.message);
            if (isMissingApiKeyError(event.message)) {
              setMissingApiKey(true);
            }
            setTextTurnBusy(false);
            break;
        }
      })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {
        // Ignore in isolated environments
      });

    return () => {
      active = false;
      if (unlisten !== null) {
        unlisten();
      }
    };
  }, [applyStatusSnapshot, client]);

  const startSession = useCallback(async (): Promise<boolean> => {
    if (runningRef.current) {
      return true;
    }
    if (startPromiseRef.current !== null) {
      return startPromiseRef.current;
    }
    const promise = (async (): Promise<boolean> => {
      setSessionBusy(true);
      setLastError(null);
      try {
        const started = await client.startVoiceSession({
          mode: modeRef.current,
          duck_policy: duckPolicyRef.current,
          reply_mode: replyModeRef.current,
          model: null,
          input_device_name: null,
          plan_id: activePlanIdRef.current,
        });
        applyStatusSnapshot(started);
        setMissingApiKey(false);
        return true;
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
        if (isMissingApiKeyError(msg)) {
          setMissingApiKey(true);
        }
        return false;
      } finally {
        setSessionBusy(false);
        startPromiseRef.current = null;
      }
    })();

    startPromiseRef.current = promise;
    return promise;
  }, [applyStatusSnapshot, client]);

  const stopSession = useCallback(async (): Promise<void> => {
    pttHeldRef.current = false;
    pttDownDispatchedRef.current = false;
    setPttHeld(false);
    setSessionBusy(true);
    try {
      const stopped = await client.stopVoiceSession();
      applyStatusSnapshot(stopped);
      setMicLevel(0);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setLastError(msg);
    } finally {
      setSessionBusy(false);
    }
  }, [applyStatusSnapshot, client]);

  const pttDown = useCallback(async (): Promise<void> => {
    const isStillHeld = (): boolean => pttHeldRef.current;
    if (isStillHeld()) {
      return;
    }
    pttHeldRef.current = true;
    setPttHeld(true);

    if (!runningRef.current) {
      const started = await startSession();
      if (!started) {
        pttHeldRef.current = false;
        setPttHeld(false);
        return;
      }
      // User already released while starting
      if (!isStillHeld()) {
        return;
      }
    }

    try {
      pttDownDispatchedRef.current = true;
      await client.voicePttDown();
      const stillDispatched = (): boolean => pttDownDispatchedRef.current;
      if (!isStillHeld() && stillDispatched()) {
        pttDownDispatchedRef.current = false;
        await client.voicePttUp();
      }
    } catch (err: unknown) {
      pttHeldRef.current = false;
      pttDownDispatchedRef.current = false;
      setPttHeld(false);
      const msg = err instanceof Error ? err.message : String(err);
      setLastError(msg);
    }
  }, [client, startSession]);

  const pttUp = useCallback(async (): Promise<void> => {
    if (!pttHeldRef.current) {
      return;
    }
    pttHeldRef.current = false;
    setPttHeld(false);

    if (startPromiseRef.current !== null) {
      await startPromiseRef.current;
    }

    if (pttDownDispatchedRef.current && runningRef.current) {
      pttDownDispatchedRef.current = false;
      try {
        await client.voicePttUp();
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
      }
    }
  }, [client]);

  const setMode = useCallback(
    async (nextMode: VoiceModeDto): Promise<void> => {
      try {
        const updated = await client.setVoiceMode({ mode: nextMode });
        applyStatusSnapshot(updated);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
      }
    },
    [applyStatusSnapshot, client],
  );

  const setDuckPolicy = useCallback(
    async (nextPolicy: PttDuckPolicyDto): Promise<void> => {
      try {
        const updated = await client.setVoiceDuckPolicy({ duck_policy: nextPolicy });
        applyStatusSnapshot(updated);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
      }
    },
    [applyStatusSnapshot, client],
  );

  const setReplyMode = useCallback(
    async (nextReplyMode: VoiceReplyModeDto): Promise<void> => {
      try {
        const updated = await client.setVoiceReplyMode({ reply_mode: nextReplyMode });
        applyStatusSnapshot(updated);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
      }
    },
    [applyStatusSnapshot, client],
  );

  const sendTextTurn = useCallback(
    async (text: string): Promise<boolean> => {
      const trimmed = text.trim();
      if (trimmed.length === 0) {
        return false;
      }
      setTextTurnBusy(true);
      setLastError(null);
      try {
        if (!runningRef.current) {
          const started = await startSession();
          if (!started) {
            setTextTurnBusy(false);
            return false;
          }
        }
        await client.sendVoiceTextTurn({ text: trimmed });
        return true;
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        setLastError(msg);
        if (isMissingApiKeyError(msg)) {
          setMissingApiKey(true);
        }
        setTextTurnBusy(false);
        return false;
      }
    },
    [client, startSession],
  );

  const clearError = useCallback((): void => {
    setLastError(null);
    setMissingApiKey(false);
  }, []);

  return {
    status,
    running,
    state,
    mode,
    duckPolicy,
    replyMode,
    micLevel,
    inputTranscript,
    outputTranscript,
    toolChips,
    lastError,
    missingApiKey,
    sessionBusy,
    textTurnBusy,
    pttHeld,
    startSession,
    stopSession,
    pttDown,
    pttUp,
    setMode,
    setDuckPolicy,
    setReplyMode,
    sendTextTurn,
    clearError,
    refreshStatus,
  };
}
