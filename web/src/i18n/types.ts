export type Locale = "en" | "zh-CN";

export interface FieldTranslation {
  label?: string;
  placeholder?: string;
  description?: string;
}

export interface RecipeTranslation {
  label?: string;
  description?: string;
  fields?: Record<string, FieldTranslation>;
  models?: Record<string, string>;
}

export interface Messages {
  // Common
  common: {
    cancel: string;
    apply: string;
    close: string;
    clear: string;
    remove: string;
    refresh: string;
    copy: string;
    copied: string;
    save: string;
    delete: string;
    confirmDelete: string;
    none: string;
    loading: string;
    unknown: string;
    moreActions: string;
    width: string;
    height: string;
    swapDimensions: string;
    matchSize: string;
    random: string;
    randomizeSeed: string;
    clearSeed: string;
  };

  // Header & navigation
  header: {
    studioTag: string;
    selectRecipe: string;
    waitingBackend: string;
    loadedTag: string;
    unloadedTag: string;
    configureModel: string;
    loadRecipe: string;
    loadingRecipe: string;
    queue: string;
    queueSummary: string;
    pipeline: string;
    toggleComposer: string;
    showComposer: string;
    hideComposer: string;
    importJson: string;
    exportJson: string;
    language: string;
    theme: string;
    themeDark: string;
    themeLight: string;
    themeSystem: string;
    localBackend: string;
    customBackend: string;
    connecting: string;
    offline: string;
    online: string;
  };

  // Backend popover
  backend: {
    title: string;
    hint: string;
    urlLabel: string;
    currentUrl: string;
    loadedRecipe: string;
    modelsDir: string;
    outputDir: string;
    heartbeat: string;
    notLoaded: string;
    disabled: string;
    resetLocal: string;
    reconnect: string;
  };

  // Composer sidebar
  composer: {
    connectPrompt: string;
    notLoadedTitle: string;
    notLoadedDesc: string;
    configureAndLoad: string;
    addNegativePrompt: string;
    hideNegativePrompt: string;
    samplingSection: string;
    advancedSection: string;
    generate: string;
    submitTask: string;
    submittingTask: string;
    submitBatch: string;
    viewQueue: string;
    activeQueueHint: string;
    loadFirst: string;
    cancelGeneration: string;
    cancelling: string;
    interrupting: string;
    elapsed: string;
    dropImagePrompt: string;
    replaceImagePrompt: string;
    addReferenceImage: string;
    addReferenceVideo: string;
    addReferenceAudio: string;
    pickFromGallery: string;
    uploadedImage: string;
    uploadedVideo: string;
    uploadedAudio: string;
    removeImageAria: string;
    resolutionAutoNote: string;
    upscalerSkipped: string;
    customSize: string;
    resPresets: string;
    resizeHandle: string;
    generationErrorTitle: string;
    batchCount: string;
    batchSize: string;
    generateBatch: string;
    batchProgressPrefix: string;
    batchOverall: string;
    shotProgressPrefix: string;
    storyboardOverall: string;
    polishPrompt: string;
    stopPromptAssist: string;
    undoPromptAssist: string;
    promptAssistDone: string;
    promptAssistFailed: string;
    enableStoryboard: string;
    storyboardTitle: string;
    storyboardSummary: string;
    switchToSingleShot: string;
    addShot: string;
    moveShotUp: string;
    moveShotDown: string;
    removeShot: string;
    shotPromptPlaceholder: string;
    shotDuration: string;
    shotSeed: string;
  };

  // Canvas & gallery stage
  stage: {
    emptyTitle: string;
    emptyGenerating: string;
    emptySubtitle: string;
    zoomPreview: string;
    copyImage: string;
    saveAs: string;
    reuseParams: string;
    copyPrompt: string;
    copyRequestJson: string;
    galleryTitle: string;
    galleryEmpty: string;
    expandGallery: string;
    collapseGallery: string;
    toggleImageInfo: string;
    promptLabel: string;
    batchBadgeTooltip: string;
    storyboardBadgeTooltip: string;
    batchPreviewTitle: string;
    prevInBatch: string;
    nextInBatch: string;
    deleteBatch: string;
    confirmDeleteBatch: string;
    storyboardFinalBadge: string;
  };

  // Expanded gallery view & ratings
  gallery: {
    title: string;
    backToPreview: string;
    searchPlaceholder: string;
    favoritesOnly: string;
    allRatings: string;
    minStars: string;
    sortLabel: string;
    sortNewest: string;
    sortOldest: string;
    sortRatingDesc: string;
    sortNameAsc: string;
    sortResolutionDesc: string;
    groupLabel: string;
    groupNone: string;
    groupDate: string;
    groupRecipe: string;
    groupRating: string;
    densityCompact: string;
    densityMedium: string;
    densityLarge: string;
    selectMode: string;
    doneSelecting: string;
    selectedCount: string;
    selectAll: string;
    clearSelection: string;
    selectGroup: string;
    batchFavorite: string;
    batchUnfavorite: string;
    batchDelete: string;
    confirmBatchDelete: string;
    noMatches: string;
    resetFilters: string;
    today: string;
    yesterday: string;
    unknownRecipe: string;
    unrated: string;
    ratingSection: string;
    favorite: string;
    unfavorite: string;
    ratingLabel: string;
    rateStarsAria: string;
    clearRatingHint: string;
    updatedFavoriteBatch: string;
    updatedUnfavoriteBatch: string;
    updateMetaFailed: string;
    expandBatch: string;
    collapseBatch: string;
    batchExpandHint: string;
    expandStoryboard: string;
    collapseStoryboard: string;
    storyboardExpandHint: string;
    batchCollapseHint: string;
  };

  // Recipe configuration modal
  configModal: {
    title: string;
    modalTitle: string;
    modalSubtitle: string;
    searchPlaceholder: string;
    noMatches: string;
    currentlyLoaded: string;
    dropTitle: string;
    dropActive: string;
    dropHint: string;
    validationFailed: string;
    generatingWarning: string;
    residencyLabel: string;
    parallelLabel: string;
    parallelAuto: string;
    parallelSingle: string;
    parallelHintAutoDp: string;
    parallelHintAutoPp: string;
    parallelHintDp: string;
    parallelHintPp: string;
    parallelHintSingle: string;
    rescanModels: string;
    selectWeight: string;
    selectLora: string;
    addLora: string;
    noLoras: string;
    loraStrength: string;
    unload: string;
    reloadAndApply: string;
    switchAndLoad: string;
    loadNow: string;
    loadingWeights: string;
  };

  // Workflow drawer
  workflow: {
    title: string;
    emptyUnloaded: string;
    emptyDisconnected: string;
    configureAndLoad: string;
    running: string;
    ready: string;
    nodeDetails: string;
    noLoras: string;
    pipelineFlow: string;
  };

  // Generation Task Queue drawer
  queue: {
    title: string;
    subtitle: string;
    emptyTitle: string;
    emptyHint: string;
    sectionRunning: string;
    sectionQueued: string;
    sectionHistory: string;
    cancelAll: string;
    clearHistory: string;
    cancelTask: string;
    restoreParams: string;
    moveUp: string;
    moveDown: string;
    dragToReorder: string;
    viewOutput: string;
    statusQueued: string;
    statusRunning: string;
    statusCompleted: string;
    statusCancelled: string;
    statusFailed: string;
    positionBadge: string;
    batchTag: string;
    shotsTag: string;
    noPrompt: string;
    taskSubmitted: string;
    taskSubmittedQueued: string;
    taskCompleted: string;
    taskCancelled: string;
    taskFailed: string;
    paramsRestored: string;
    paramsRestoreFailed: string;
    paramsRestoredDifferentRecipe: string;
    reorderFailed: string;
    clearedHistory: string;
  };

  // Lightbox
  lightbox: {
    ariaLabel: string;
    fit: string;
    zoomIn: string;
    zoomOut: string;
    inspector: string;
    prevImage: string;
    nextImage: string;
    fileAndRecipe: string;
    resolution: string;
    sizeFormat: string;
    residency: string;
    createdAt: string;
    noMeta: string;
    prompt: string;
    translatePrompt: string;
    showOriginalPrompt: string;
    stopTranslate: string;
    negativePrompt: string;
    parameters: string;
    models: string;
    timings: string;
    shortcutsHint: string;
  };

  // Drop overlay & toasts
  toasts: {
    dropOverlayTitle: string;
    dropOverlaySubtitle: string;
    switchingRecipe: string;
    loadedRecipe: string;
    loadFailed: string;
    unloadedRecipe: string;
    unloadFailed: string;
    generationDone: string;
    generationDoneBatch: string;
    generationCancelled: string;
    generationAborted: string;
    generationFailed: string;
    generationReconnecting: string;
    generationResumed: string;
    unsupportedFile: string;
    fileTooLarge: string;
    fileReadFailed: string;
    notConnected: string;
    validationFailedCount: string;
    importSuccessSummary: string;
    importSuccessToast: string;
    exportedJson: string;
    copiedImage: string;
    copyFailed: string;
    savedImage: string;
    saveFailed: string;
    deletedImage: string;
    deletedBatch: string;
    deleteFailed: string;
    reusedParams: string;
    copiedItem: string;
    copyItemFailed: string;
    clipboardUnsupported: string;
  };

  // Errors from imageActions / api
  errors: {
    streamUnavailable: string;
    canvasUnavailable: string;
    pngConvertFailed: string;
    imageClipboardUnsupported: string;
    fetchImageFailed: string;
  };

  // Validation error templates
  validation: {
    emptyFile: string;
    syntaxError: string;
    rootNotObject: string;
    legacyComfyui: string;
    missingRecipe: string;
    unregisteredRecipe: string;
    residencyString: string;
    residencyUnsupported: string;
    modelsNotObject: string;
    modelsUnknownKey: string;
    modelsMissingRequired: string;
    modelsArrayRequired: string;
    modelsLoraEntryObject: string;
    modelsLoraPathRequired: string;
    modelsPathTraversal: string;
    modelsLoraStrengthNumber: string;
    modelsFileNotFound: string;
    modelsStringRequired: string;
    paramsNotObject: string;
    paramsUnknownKey: string;
    paramIntegerRequired: string;
    paramOutOfRange: string;
    paramMultipleOf: string;
    paramMissingRequired: string;
    paramStringRequired: string;
    paramEmptyRequired: string;
    paramImageArrayRequired: string;
    paramImageItemRequired: string;
    paramImageMinCount: string;
    paramImageMaxCount: string;
    paramSeedInvalid: string;
    paramMinValue: string;
    paramMaxValue: string;
    paramNumberRequired: string;
    paramBooleanRequired: string;
    paramSelectInvalid: string;
  };

  // Domain dictionaries (extensible; unknown keys fall back to backend schema)
  stages: Record<string, string>;
  timings: Record<string, string>;
  residency: Record<string, { label: string; hint: string }>;
  options: Record<string, Record<string, string>>;
  fields: Record<string, FieldTranslation>;
  modelSlots: Record<string, string>;
  recipes: Record<string, RecipeTranslation>;
}
