import { useEffect, useState } from "react";
import type { ServerInfo } from "../client";
import { useI18n } from "../i18n";
import { Alert, Badge, Button, IconRefresh, Input, Popover, Tooltip } from "../ui";
import styles from "./BackendPopover.module.scss";

export interface BackendPopoverProps {
  serverInfo: ServerInfo | null;
  backendUrl: string;
  connectionState: "connecting" | "online" | "offline";
  connectionError: string | null;
  heartbeatLatencyMs?: number | null;
  onChangeBackendUrl: (url: string) => void;
  onReconnect: () => void;
}

export function BackendPopover({
  serverInfo,
  backendUrl,
  connectionState,
  connectionError,
  heartbeatLatencyMs = null,
  onChangeBackendUrl,
  onReconnect,
}: BackendPopoverProps) {
  const { messages, fmt } = useI18n();
  const [open, setOpen] = useState(false);
  const [draftUrl, setDraftUrl] = useState(backendUrl);

  useEffect(() => {
    setDraftUrl(backendUrl);
  }, [backendUrl]);

  const displayBackend = backendUrl || window.location.origin;
  const deviceLabel =
    serverInfo?.devices && serverInfo.devices.length > 0
      ? serverInfo.devices.join(",")
      : String(serverInfo?.device ?? 0);
  const parallelSummary =
    serverInfo?.devices && serverInfo.devices.length > 1
      ? `${(serverInfo.parallel_mode || "dp").toUpperCase()} · cuda:${deviceLabel}${
          serverInfo.concurrency ? ` (×${serverInfo.concurrency})` : ""
        }`
      : null;

  const statusText =
    connectionState === "online"
      ? backendUrl
        ? messages.header.customBackend
        : fmt(messages.header.localBackend, { device: deviceLabel })
      : connectionState === "connecting"
        ? messages.header.connecting
        : messages.header.offline;

  const badgeTone =
    connectionState === "online"
      ? "ok"
      : connectionState === "connecting"
        ? "warn"
        : "danger";

  const badgeLabel =
    connectionState === "online"
      ? messages.header.online
      : connectionState === "connecting"
        ? messages.header.connecting
        : messages.header.offline;

  const applyUrl = () => {
    onChangeBackendUrl(draftUrl);
    setOpen(false);
  };

  const resetLocal = () => {
    setDraftUrl("");
    onChangeBackendUrl("");
    setOpen(false);
  };

  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      width={340}
      align="end"
      trigger={
        <Tooltip content={connectionError || displayBackend}>
          <button
            type="button"
            className={`${styles.connBtn} ${styles[connectionState]}`}
            onClick={() => setOpen((v) => !v)}
          >
            <span className={styles.dot} aria-hidden="true" />
            <span>{statusText}</span>
          </button>
        </Tooltip>
      }
    >
      <div className={styles.body}>
        <div className={styles.head}>
          <span className={styles.title}>{messages.backend.title}</span>
          <Badge tone={badgeTone}>{badgeLabel}</Badge>
        </div>
        <p className={styles.hint}>{messages.backend.hint}</p>

        <div className={styles.field}>
          <label className={styles.label} htmlFor="backend-url-input">
            {messages.backend.urlLabel}
          </label>
          <Input
            id="backend-url-input"
            mono
            placeholder={window.location.origin}
            value={draftUrl}
            onChange={(e) => setDraftUrl(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") applyUrl();
            }}
          />
        </div>

        {connectionError && <Alert tone="error">{connectionError}</Alert>}

        {serverInfo && (
          <div className={styles.meta}>
            <div className={styles.metaRow}>
              <span>{messages.backend.currentUrl}</span>
              <Tooltip content={displayBackend}>
                <code>{displayBackend}</code>
              </Tooltip>
            </div>
            <div className={styles.metaRow}>
              <span>{messages.backend.loadedRecipe}</span>
              <code>{serverInfo.recipe || messages.backend.notLoaded}</code>
            </div>
            {parallelSummary && (
              <div className={styles.metaRow}>
                <span>GPU</span>
                <code>{parallelSummary}</code>
              </div>
            )}
            <div className={styles.metaRow}>
              <span>{messages.backend.modelsDir}</span>
              <Tooltip content={serverInfo.models_dir}>
                <code>{serverInfo.models_dir}</code>
              </Tooltip>
            </div>
            <div className={styles.metaRow}>
              <span>{messages.backend.outputDir}</span>
              <Tooltip content={serverInfo.output_dir || undefined}>
                <code>{serverInfo.output_dir || messages.backend.disabled}</code>
              </Tooltip>
            </div>
            {heartbeatLatencyMs !== null && connectionState === "online" && (
              <div className={styles.metaRow}>
                <span>{messages.backend.heartbeat}</span>
                <code>{heartbeatLatencyMs} ms</code>
              </div>
            )}
          </div>
        )}

        <div className={styles.actions}>
          <Button variant="ghost" size="xs" onClick={resetLocal}>
            {messages.backend.resetLocal}
          </Button>
          <Button variant="secondary" size="xs" onClick={onReconnect}>
            <IconRefresh size={13} />
            <span>{messages.backend.reconnect}</span>
          </Button>
          <Button variant="primary" size="xs" onClick={applyUrl}>
            {messages.common.apply}
          </Button>
        </div>
      </div>
    </Popover>
  );
}
