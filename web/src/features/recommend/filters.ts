import { z } from 'zod'
import { modes } from '../../shared/types'
import type { ModCombo, RecommendFilters, RecommendRequest } from '../../shared/types'
import { rangeFilters } from './rangeFilters'
import type { RangeParam } from './rangeFilters'

export const maxBeatmaps = 100
export const resultCount = 200
export const mods = ['ez', 'hd', 'ht', 'dt', 'hr', 'fl'] as const
export type Mod = typeof mods[number]
const rareMods: readonly Mod[] = ['ez', 'ht', 'fl']
export const conflictingMod: Partial<Record<Mod, Mod>> = { ez: 'hr', hr: 'ez', ht: 'dt', dt: 'ht' }
export const modCombos = mods
  .reduce<Mod[][]>((combos, mod) => [
    ...combos,
    ...combos.filter((combo) => combo.every((other) => other !== conflictingMod[mod])).map((combo) => [...combo, mod]),
  ], [[]])
  .map((combo) => (combo.join('') || 'nm') as ModCombo)
export const statuses = ['ranked', 'loved', 'unranked'] as const

const monthSchema = z.string().regex(/^\d{4}-(0[1-9]|1[0-2])$/).optional().catch(undefined)
const numberSchema = z.number().finite().nonnegative().optional().catch(undefined)

export const recommendSearchSchema = z.object({
  mode: z.enum(modes).catch('std'),
  beatmap: z.preprocess((value) => value === undefined || value === null ? '' : String(value), z.string()).catch(''),
  ...Object.fromEntries(rangeFilters.flatMap((filter) => filter.params.map((param) => [param, numberSchema]))) as Record<RangeParam, typeof numberSchema>,
  mods: z.enum(['off', ...modCombos]).optional().catch(undefined),
  status: z.array(z.enum(statuses)).optional().catch(undefined),
  minDate: monthSchema,
  maxDate: monthSchema,
  group: z.union([z.literal('random'), z.number().int().nonnegative()]).catch(0),
})

export type RecommendSearch = z.infer<typeof recommendSearchSchema>

export const defaultSearch: RecommendSearch = { beatmap: '', mode: 'std', group: 0 }

export function clearFilters(search: RecommendSearch): RecommendSearch {
  return { beatmap: search.beatmap, mode: search.mode, group: search.group }
}

export function selectedMods(search: RecommendSearch, groupMods?: ModCombo): ModCombo | undefined {
  if (search.mods === 'off') {
    return undefined
  }
  const hasPpRange = search.minPp !== undefined || search.maxPp !== undefined
  return search.mods ?? groupMods ?? (hasPpRange ? 'nm' : undefined)
}

function hasModdedFilter(search: RecommendSearch) {
  return rangeFilters.some(({ key, params }) => !(key === 'cs' && search.mode === 'mania') && params.some((param) => search[param] !== undefined))
}

export function requestedMods(search: RecommendSearch, groupMods?: ModCombo) {
  const selected = selectedMods(search, groupMods)
  const isRare = rareMods.some((mod) => selected?.includes(mod))
  return isRare || hasModdedFilter(search) ? selected ?? 'nm' : undefined
}

export function differOnlyInMods(first: RecommendRequest, second: RecommendRequest) {
  const withoutMods = (request: RecommendRequest) => JSON.stringify({ ...request, filters: { ...request.filters, mods: null } })
  return withoutMods(first) === withoutMods(second)
}

export function buildRecommendRequest(search: RecommendSearch, beatmapIds: number[], groupMods?: ModCombo, topK = resultCount): RecommendRequest {
  const filters: RecommendFilters = {
    mods: requestedMods(search, groupMods) ?? null,
    status: search.status,
    min_date: search.minDate ?? null,
    max_date: search.maxDate ?? null,
    exclude_same_set: true,
  }
  for (const { params, api } of rangeFilters) {
    filters[api[0]] = search[params[0]] ?? null
    filters[api[1]] = search[params[1]] ?? null
  }
  return {
    mode: search.mode,
    beatmap_ids: beatmapIds,
    top_k: topK,
    offset: 0,
    filters,
    distinct: true,
  }
}
