import type { BeatmapMetadata, Mode } from './types'

export function displayTitle(beatmap: BeatmapMetadata): string {
  return beatmap.title ?? `Beatmap ${beatmap.beatmap_id}`
}

export function formatFixedNumber(value: number | null, digits: number): string {
  return value === null ? '-' : value.toFixed(digits)
}

export function formatLength(value: number | null): string {
  if (value === null) {
    return '-'
  }
  const totalSeconds = Math.round(value)
  const minutes = Math.floor(totalSeconds / 60)
  const seconds = String(totalSeconds % 60).padStart(2, '0')
  return `${minutes}:${seconds}`
}

const countFormat = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1, maximumSignificantDigits: 3, roundingPriority: 'lessPrecision' })

export function formatCount(value: number): string {
  return countFormat.format(value)
}

export function formatMatch(value: number): string {
  return `${(value * 100).toFixed(0)}%`
}

type DifficultyValues = Record<'ar' | 'cs' | 'od' | 'hp', number | null>

export function difficultyStats(mode: Mode, { ar, cs, od, hp }: DifficultyValues) {
  const stats: [label: string, value: number | null][] = [['OD', od], ['HP', hp]]
  if (mode !== 'taiko') {
    stats.unshift([mode === 'mania' ? 'KY' : 'CS', cs])
  }
  if (mode === 'std' || mode === 'catch') {
    stats.unshift(['AR', ar])
  }
  return stats.map(([label, value]) => ({ label, value: value === 10 ? '10\u2008' : formatFixedNumber(value, 1) }))
}

const statusLabels: Record<string, string> = {
  '-2': 'graveyard',
  '-1': 'wip',
  '0': 'pending',
  '1': 'ranked',
  '2': 'approved',
  '3': 'qualified',
  '4': 'loved',
}

export function statusLabel(status: string | null): string {
  return status === null ? 'unknown status' : statusLabels[status] ?? status
}
