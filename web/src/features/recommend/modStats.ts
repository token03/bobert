import type { BeatmapMetadata, Mode, ModCombo } from '../../shared/types'

type Window = readonly [easiest: number, middle: number, hardest: number]
type Difficulty = 'ar' | 'cs' | 'accuracy' | 'drain'

const preempt: Window = [1800, 1200, 450]
const rateAdjustedWindows: Partial<Record<Mode, Partial<Record<Difficulty, Window>>>> = {
  std: { ar: preempt, accuracy: [80, 50, 20] },
  taiko: { accuracy: [50, 35, 20] },
  catch: { ar: preempt },
}
const maniaPerfectWindow: Window = [22.4, 19.4, 13.9]

function shrinkWindow(difficulty: number, factor: number, [easiest, middle, hardest]: Window) {
  const slope = difficulty > 5 ? middle - hardest : easiest - middle
  const duration = (middle - (difficulty - 5) / 5 * slope) / factor
  return 5 + 5 * (middle - duration) / (duration < middle ? middle - hardest : easiest - middle)
}

function moddedDifficulty(stat: Difficulty, value: number, mode: Mode, mods: ModCombo, rate: number) {
  if (mode === 'mania' && stat === 'cs') {
    return value
  }
  if (mode === 'mania' && stat === 'accuracy') {
    return shrinkWindow(value, mods.includes('ez') ? 1 / 1.4 : mods.includes('hr') ? 1.4 : 1, maniaPerfectWindow)
  }
  const harder = stat === 'cs' ? 1.3 : 1.4
  const adjusted = Math.min(10, value * (mods.includes('ez') ? 0.5 : mods.includes('hr') ? harder : 1))
  const window = rateAdjustedWindows[mode]?.[stat]
  return window ? shrinkWindow(adjusted, rate, window) : adjusted
}

export function moddedStats(beatmap: BeatmapMetadata, mods: ModCombo) {
  const { stars, total_length: length, bpm, ar, cs, accuracy, drain, mode } = beatmap
  if (mods === 'nm') {
    return { stars, length, bpm, ar, cs, accuracy, drain }
  }
  const difficulty = 'difficulties' in beatmap ? beatmap.difficulties[mods] : undefined
  const rate = mods.includes('dt') ? 1.5 : mods.includes('ht') ? 0.75 : 1
  const adjust = (stat: Difficulty) => {
    const value = beatmap[stat]
    return value === null ? null : Number(moddedDifficulty(stat, value, mode, mods, rate).toFixed(2))
  }
  return {
    stars: difficulty?.stars ?? null,
    length: length === null ? null : length / rate,
    bpm: bpm === null ? null : bpm * rate,
    ar: adjust('ar'),
    cs: adjust('cs'),
    accuracy: adjust('accuracy'),
    drain: adjust('drain'),
  }
}
