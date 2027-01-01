import type { components } from './schema'

export type BeatmapMetadata = components['schemas']['BeatmapSummary'] | components['schemas']['RecommendedBeatmap'] | components['schemas']['ScoredBeatmap']

export type RecommendRequest = components['schemas']['RecommendRequest']
export type RecommendFilters = components['schemas']['RecommendFilters']
export type Histogram = components['schemas']['Histogram']
export type ModCombo = NonNullable<RecommendFilters['mods']>

export const modes = ['std', 'taiko', 'catch', 'mania'] as const
export type Mode = typeof modes[number]
export const modeLabels: Record<Mode, string> = { std: 'osu!', taiko: 'taiko', catch: 'catch', mania: 'mania' }
