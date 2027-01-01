import type { Histogram, RecommendFilters } from '../../shared/types'

export type Range = readonly [number, number]

type NumericFilter = { [K in keyof RecommendFilters]-?: NonNullable<RecommendFilters[K]> extends number ? K : never }[keyof RecommendFilters]
export type RangeParam = 'minSr' | 'maxSr' | 'minPp' | 'maxPp' | 'minAr' | 'maxAr' | 'minCs' | 'maxCs' | 'minBpm' | 'maxBpm' | 'minLength' | 'maxLength'

export type RangeFilterConfig = {
  key: 'stars' | 'pp' | 'ar' | 'cs' | 'bpm' | 'length'
  params: readonly [RangeParam, RangeParam]
  api: readonly [NumericFilter, NumericFilter]
  label: string
  name: string
  stat: string
  stops: readonly number[]
  overflowMax?: boolean
  step: number
  largeStep: number
  precision: number
  inputMode?: 'text'
  inputPattern: RegExp
  formatValue: (value: number) => string
  formatLabel: (stop: number) => string
  parseValue: (text: string) => number | null
}

export function roundTo(value: number, precision: number) {
  const decimals = Math.max(0, -Math.floor(Math.log10(precision)))
  return Number((Math.round(value / precision) * precision).toFixed(decimals))
}

function evenStops(min: number, max: number, width: number) {
  return Array.from({ length: Math.round((max - min) / width) + 1 }, (_, index) => min + index * width)
}

export function histogramStops({ min, width, counts }: Histogram) {
  return evenStops(min, min + counts.length * width, width)
}

function roundStep(roughStep: number) {
  const magnitude = 10 ** Math.floor(Math.log10(roughStep))
  return [1, 2, 5, 10].map((multiple) => multiple * magnitude).find((step) => step >= roughStep)!
}

export function playedRange(values: readonly number[], bars = 10) {
  const lowest = Math.min(...values)
  const highest = Math.max(...values)
  const width = roundStep(Math.max(1, (highest - lowest) / bars))
  const bins = values.map((value) => Math.floor(value / width))
  const firstBin = Math.floor(lowest / width)
  const counts = Array.from({ length: Math.floor(highest / width) + 1 }, (_, bin) => bins.filter((other) => other === bin).length)
  const stops = evenStops(firstBin * width, counts.length * width, width)
  return { stops: firstBin > 0 ? [0, ...stops] : stops, histogram: { min: 0, width, counts } }
}

function parseNumber(text: string) {
  const number = Number.parseFloat(text)
  return Number.isFinite(number) ? number : null
}

function parseDuration(text: string) {
  const parts = text.trim().split(':')
  if (parts.length > 3 || parts.some((part) => !/^\d+(\.\d+)?$/.test(part))) {
    return null
  }
  return parts.reduce((total, part) => total * 60 + Number(part), 0)
}

function formatDuration(value: number) {
  const hours = Math.floor(value / 3600)
  const minutes = Math.floor(value % 3600 / 60)
  const seconds = String(Math.round(value % 60)).padStart(2, '0')
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, '0')}:${seconds}` : `${minutes}:${seconds}`
}

const formatInteger = (value: number) => String(Math.round(value))
const formatDecimal = (value: number) => value.toFixed(Number.isInteger(Math.round(value * 100) / 10) ? 1 : 2)

function difficultyFilter(key: 'ar' | 'cs', label: string, params: RangeFilterConfig['params'], api: RangeFilterConfig['api']): RangeFilterConfig {
  const formatValue = (value: number) => value.toFixed(1)
  return {
    key,
    stat: key,
    params,
    api,
    label,
    name: key,
    stops: evenStops(0, 10, 1),
    step: 0.1,
    largeStep: 0.5,
    precision: 0.1,
    inputPattern: /^\d{0,2}(\.\d?)?$/,
    formatValue,
    formatLabel: String,
    parseValue: parseNumber,
  }
}

export const rangeFilters: readonly RangeFilterConfig[] = [
  {
    key: 'stars',
    stat: 'stars',
    params: ['minSr', 'maxSr'],
    api: ['min_sr', 'max_sr'],
    label: 'Star rating',
    name: 'stars',
    stops: evenStops(0, 12, 1),
    overflowMax: true,
    step: 0.1,
    largeStep: 0.5,
    precision: 0.01,
    inputPattern: /^\d{0,2}(\.\d{0,2})?$/,
    formatValue: formatDecimal,
    formatLabel: String,
    parseValue: parseNumber,
  },
  {
    key: 'pp',
    stat: 'pp',
    params: ['minPp', 'maxPp'],
    api: ['min_pp', 'max_pp'],
    label: 'Performance points',
    name: 'pp',
    stops: evenStops(0, 1000, 100),
    overflowMax: true,
    step: 10,
    largeStep: 50,
    precision: 1,
    inputPattern: /^\d{0,4}$/,
    formatValue: formatInteger,
    formatLabel: String,
    parseValue: parseNumber,
  },
  difficultyFilter('ar', 'Approach rate', ['minAr', 'maxAr'], ['min_ar', 'max_ar']),
  difficultyFilter('cs', 'Circle size', ['minCs', 'maxCs'], ['min_cs', 'max_cs']),
  {
    key: 'bpm',
    stat: 'bpm',
    params: ['minBpm', 'maxBpm'],
    api: ['min_bpm', 'max_bpm'],
    label: 'BPM',
    name: 'bpm',
    stops: evenStops(60, 320, 20),
    overflowMax: true,
    step: 5,
    largeStep: 20,
    precision: 1,
    inputPattern: /^\d{0,4}$/,
    formatValue: formatInteger,
    formatLabel: String,
    parseValue: parseNumber,
  },
  {
    key: 'length',
    stat: 'total_length',
    params: ['minLength', 'maxLength'],
    api: ['min_length', 'max_length'],
    label: 'Length',
    name: 'length',
    stops: evenStops(0, 600, 60),
    overflowMax: true,
    step: 5,
    largeStep: 30,
    precision: 1,
    inputMode: 'text',
    inputPattern: /^[\d:]{0,7}$/,
    formatValue: formatDuration,
    formatLabel: formatDuration,
    parseValue: parseDuration,
  },
]

export function formatRange(min: number | undefined, max: number | undefined, config: RangeFilterConfig) {
  if (min === undefined && max === undefined) {
    return null
  }
  if (min === max) {
    return [config.formatValue(min!)]
  }
  if (min === undefined) {
    return [`≤${config.formatValue(max!)}`]
  }
  if (max === undefined) {
    return [`≥${config.formatValue(min)}`]
  }
  return [config.formatValue(min), config.formatValue(max)]
}
