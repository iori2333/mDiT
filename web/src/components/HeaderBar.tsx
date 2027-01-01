import type { RecipeEntry, ServerInfo } from "../client";
import { useI18n } from "../i18n";
import { useTheme } from "../theme";
import {
  Button,
  DropdownMenu,
  IconDownload,
  IconGlobe,
  IconMonitor,
  IconMoon,
  IconMore,
  IconQueue,
  IconRefresh,
  IconSidebar,
  IconSun,
  IconUpload,
  IconWorkflow,
  Tooltip,
  type MenuEntry,
} from "../ui";
import { BackendPopover } from "./BackendPopover";
import styles from "./HeaderBar.module.scss";

export interface HeaderBarProps {
  serverInfo: ServerInfo | null;
  selectedRecipeId: string;
  onOpenRecipeConfig: () => void;
  isLoadingRecipe: boolean;
  composerOpen: boolean;
  onToggleComposer: () => void;
  queueOpen?: boolean;
  onToggleQueue?: () => void;
  runningCount?: number;
  queuedCount?: number;
  primaryProgress?: number | null;
  workflowOpen: boolean;
  onToggleWorkflow: () => void;
  onImportRequestJson: () => void;
  onExportRequestJson: () => void;
  backendUrl: string;
  onChangeBackendUrl: (url: string) => void;
  connectionState: "connecting" | "online" | "offline";
  connectionError: string | null;
  heartbeatLatencyMs?: number | null;
  onReconnect: () => void;
}

export function HeaderBar({
  serverInfo,
  selectedRecipeId,
  onOpenRecipeConfig,
  isLoadingRecipe,
  composerOpen,
  onToggleComposer,
  queueOpen = false,
  onToggleQueue,
  runningCount = 0,
  queuedCount = 0,
  primaryProgress = null,
  workflowOpen,
  onToggleWorkflow,
  onImportRequestJson,
  onExportRequestJson,
  backendUrl,
  onChangeBackendUrl,
  connectionState,
  connectionError,
  heartbeatLatencyMs,
  onReconnect,
}: HeaderBarProps) {
  const { locale, messages, fmt, setLocale, toggleLocale, recipeLabel, residencyLabel } =
    useI18n();
  const { preference, resolved, setPreference, cycleTheme } = useTheme();

  const recipes: RecipeEntry[] = serverInfo?.available_recipes ?? [];
  const selectedRecipe =
    recipes.find((r) => r.id === selectedRecipeId) ?? recipes[0] ?? null;
  const loadedId = serverInfo?.recipe ?? null;
  const isSelectedLoaded = Boolean(selectedRecipe && selectedRecipe.id === loadedId);

  const themeIcon =
    preference === "system" ? (
      <IconMonitor size={15} />
    ) : resolved === "dark" ? (
      <IconMoon size={15} />
    ) : (
      <IconSun size={15} />
    );

  const menuEntries: MenuEntry[] = [
    { kind: "label", text: "Request JSON" },
    {
      kind: "item",
      id: "import-json",
      label: messages.header.importJson,
      icon: <IconUpload size={14} />,
      onSelect: onImportRequestJson,
    },
    {
      kind: "item",
      id: "export-json",
      label: messages.header.exportJson,
      icon: <IconDownload size={14} />,
      disabled: !selectedRecipe,
      onSelect: onExportRequestJson,
    },
    { kind: "separator" },
    { kind: "label", text: messages.header.theme },
    {
      kind: "item",
      id: "theme-dark",
      label: messages.header.themeDark,
      icon: <IconMoon size={14} />,
      checked: preference === "dark",
      onSelect: () => setPreference("dark"),
    },
    {
      kind: "item",
      id: "theme-light",
      label: messages.header.themeLight,
      icon: <IconSun size={14} />,
      checked: preference === "light",
      onSelect: () => setPreference("light"),
    },
    {
      kind: "item",
      id: "theme-system",
      label: messages.header.themeSystem,
      icon: <IconMonitor size={14} />,
      checked: preference === "system",
      onSelect: () => setPreference("system"),
    },
    { kind: "separator" },
    { kind: "label", text: messages.header.language },
    {
      kind: "item",
      id: "lang-en",
      label: "English",
      icon: <IconGlobe size={14} />,
      checked: locale === "en",
      onSelect: () => setLocale("en"),
    },
    {
      kind: "item",
      id: "lang-zh",
      label: "简体中文",
      icon: <IconGlobe size={14} />,
      checked: locale === "zh-CN",
      onSelect: () => setLocale("zh-CN"),
    },
    { kind: "separator" },
    {
      kind: "item",
      id: "reconnect",
      label: messages.backend.reconnect,
      icon: <IconRefresh size={14} />,
      onSelect: onReconnect,
    },
  ];

  const dotClass = isLoadingRecipe
    ? styles.recipeDotLoading
    : isSelectedLoaded
      ? styles.recipeDotLoaded
      : "";

  const triggerText = isLoadingRecipe
    ? messages.header.loadingRecipe
    : selectedRecipe
      ? recipeLabel(selectedRecipe)
      : messages.header.waitingBackend;

  const triggerMeta = isSelectedLoaded
    ? selectedRecipe?.residency
      ? residencyLabel(selectedRecipe.residency)
      : messages.header.loadedTag
    : selectedRecipe
      ? messages.header.unloadedTag
      : null;

  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <Button
          variant="ghost"
          size="sm"
          iconOnly
          active={composerOpen}
          onClick={onToggleComposer}
          title={composerOpen ? messages.header.hideComposer : messages.header.showComposer}
          aria-label={messages.header.toggleComposer}
        >
          <IconSidebar size={15} />
        </Button>

        <div className={styles.brand}>
          <span className={styles.mark} aria-hidden="true">
            m
          </span>
          <span className={styles.brandName}>mdit</span>
        </div>

        <div className={styles.divider} />

        <Tooltip
          content={
            selectedRecipe
              ? `${selectedRecipe.id} — ${messages.configModal.modalTitle}`
              : messages.header.waitingBackend
          }
        >
          <button
            type="button"
            className={styles.recipeTrigger}
            disabled={recipes.length === 0 || isLoadingRecipe || connectionState !== "online"}
            onClick={onOpenRecipeConfig}
            aria-label={messages.header.selectRecipe}
          >
            <span className={`${styles.recipeDot} ${dotClass}`} aria-hidden="true" />
            <span className={styles.recipeName}>{triggerText}</span>
            {triggerMeta && <span className={styles.recipeMeta}>{triggerMeta}</span>}
          </button>
        </Tooltip>
      </div>

      <div className={styles.right}>
        {onToggleQueue && (
          <Button
            variant="ghost"
            size="sm"
            active={queueOpen}
            className={styles.queueBtn}
            onClick={onToggleQueue}
            title={
              runningCount + queuedCount > 0
                ? fmt(messages.header.queueSummary, {
                    running: runningCount,
                    queued: queuedCount,
                  })
                : messages.queue.title
            }
          >
            <IconQueue size={15} />
            <span className={styles.hideMobile}>{messages.header.queue}</span>
            {runningCount + queuedCount > 0 && (
              <span
                className={`${styles.queueBadge} ${runningCount > 0 ? styles.queueBadgeRunning : ""}`}
              >
                {runningCount + queuedCount}
              </span>
            )}
            {runningCount > 0 && (
              <span className={styles.queueProgressBar} aria-hidden="true">
                <span
                  className={styles.queueProgressFill}
                  style={{
                    width: `${Math.max(8, Math.min(100, Math.round((primaryProgress ?? 0.08) * 100)))}%`,
                  }}
                />
              </span>
            )}
          </Button>
        )}

        <Button
          variant="ghost"
          size="sm"
          active={workflowOpen}
          onClick={onToggleWorkflow}
          title={messages.workflow.title}
        >
          <IconWorkflow size={15} />
          <span className={styles.hideMobile}>{messages.header.pipeline}</span>
        </Button>

        <Button
          variant="ghost"
          size="sm"
          className={styles.localeBtn}
          onClick={toggleLocale}
          title={messages.header.language}
          aria-label={messages.header.language}
        >
          {locale === "zh-CN" ? "EN" : "中"}
        </Button>

        <Button
          variant="ghost"
          size="sm"
          iconOnly
          onClick={cycleTheme}
          title={`${messages.header.theme}: ${
            preference === "dark"
              ? messages.header.themeDark
              : preference === "light"
                ? messages.header.themeLight
                : messages.header.themeSystem
          }`}
          aria-label={messages.header.theme}
        >
          {themeIcon}
        </Button>

        <BackendPopover
          serverInfo={serverInfo}
          backendUrl={backendUrl}
          connectionState={connectionState}
          connectionError={connectionError}
          heartbeatLatencyMs={heartbeatLatencyMs}
          onChangeBackendUrl={onChangeBackendUrl}
          onReconnect={onReconnect}
        />

        <DropdownMenu
          align="end"
          entries={menuEntries}
          trigger={({ open, onClick }) => (
            <Button
              variant="ghost"
              size="sm"
              iconOnly
              active={open}
              onClick={onClick}
              aria-label={messages.common.moreActions}
              title={messages.common.moreActions}
            >
              <IconMore size={15} />
            </Button>
          )}
        />
      </div>
    </header>
  );
}
