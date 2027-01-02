import { useState } from 'react'
import type { KeyboardEvent, PointerEvent } from 'react'
import { Slider } from '@base-ui/react/slider'
import type { Histogram } from '../../shared/types'
import { SlopeDither } from './Dither'
import { InlineFilter } from './InlineFilter'
import { formatRange, roundTo } from './filters'
import type { Range, RangeFilterConfig } from './filters'
import styles from './RecommendForm.module.css'

type RangeFilterProps = {
  config: RangeFilterConfig
  histogram: Histogram | undefined
  min: number | undefined
  max: number | undefined
  onValueCommit: (min: number | undefined, max: number | undefined) => void
}

type Drag = {
  start: number
  end: number
}

function chunkAt({ currentTarget, clientX }: PointerEvent<HTMLElement>) {
  const following = [...currentTarget.children].findIndex((chunk) => clientX < chunk.getBoundingClientRect().right)
  return following === -1 ? currentTarget.children.length - 1 : following
}

function useChunkDrag(chunks: readonly Range[], onSelect: (range: Range) => void) {
  const [drag, setDrag] = useState<Drag | null>(null)
  const dragged: Range | null = drag && [chunks[Math.min(drag.start, drag.end)][0], chunks[Math.max(drag.start, drag.end)][1]]

  const handlers = {
    onPointerDown(event: PointerEvent<HTMLElement>) {
      if (event.button === 0) {
        event.currentTarget.setPointerCapture(event.pointerId)
        setDrag({ start: chunkAt(event), end: chunkAt(event) })
      }
    },
    onPointerMove(event: PointerEvent<HTMLElement>) {
      if (drag) {
        setDrag({ ...drag, end: chunkAt(event) })
      }
    },
    onPointerUp() {
      if (dragged) {
        onSelect(dragged)
        setDrag(null)
      }
    },
    onPointerCancel() {
      setDrag(null)
    },
  }

  return { dragged, handlers }
}

const keyCounts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
const keyChunks = keyCounts.map((keys) => [keys, keys] as const)

export function KeyFilter({ min, max, onValueCommit }: Pick<RangeFilterProps, 'min' | 'max' | 'onValueCommit'>) {
  const value: Range | null = min === undefined || max === undefined ? null : [min, max]
  const { dragged, handlers } = useChunkDrag(keyChunks, select)
  const selected = dragged ?? value

  function select([low, high]: Range) {
    if (low === min && high === max) {
      onValueCommit(undefined, undefined)
    } else {
      onValueCommit(low, high)
    }
  }

  return (
    <InlineFilter
      label="Key count"
      name="keys"
      value={!value ? null : min === max ? [`${min}K`] : [String(min), `${max}K`]}
      onClear={() => onValueCommit(undefined, undefined)}
    >
      <span className={styles['key-strip']} role="group" aria-label="Key count" {...handlers}>
        {keyCounts.map((keys) => (
          <button
            key={keys}
            className={styles['key-option']}
            type="button"
            aria-label={`${keys}K`}
            aria-pressed={selected !== null && keys >= selected[0] && keys <= selected[1]}
            onClick={(event) => {
              const fromKeyboard = event.detail === 0
              if (fromKeyboard) {
                select([keys, keys])
              }
            }}
          >
            {keys}
          </button>
        ))}
      </span>
    </InlineFilter>
  )
}

export function RangeFilter({ config, histogram, min, max, onValueCommit }: RangeFilterProps) {
  return (
    <InlineFilter
      label={config.label}
      name={config.key}
      value={formatRange(min, max, config)}
      onClear={() => onValueCommit(undefined, undefined)}
    >
      <RangeControls config={config} histogram={histogram} min={min} max={max} onValueCommit={onValueCommit} />
    </InlineFilter>
  )
}

const sliderResolution = 1000
const labelInterval = 2
const minBarHeight = 0.14
const stepKeys: Record<string, number> = { ArrowRight: 1, ArrowUp: 1, PageUp: 1, ArrowLeft: -1, ArrowDown: -1, PageDown: -1 }

function toPosition(value: number, stops: readonly number[]) {
  const segment = Math.min(stops.length - 2, Math.max(0, stops.findLastIndex((stop) => stop <= value)))
  const within = (value - stops[segment]) / (stops[segment + 1] - stops[segment])
  return Math.min(1, Math.max(0, (segment + within) / (stops.length - 1)))
}

function fromPosition(position: number, stops: readonly number[]) {
  const scaled = position * (stops.length - 1)
  const segment = Math.min(stops.length - 2, Math.floor(scaled))
  return stops[segment] + (scaled - segment) * (stops[segment + 1] - stops[segment])
}

function countBetween([low, high]: Range, { min, width, counts }: Histogram) {
  return counts.reduce((total, count, index) => {
    const binLow = min + index * width
    const overlap = Math.min(high, binLow + width) - Math.max(low, binLow)
    return total + count * Math.max(0, overlap) / width
  }, 0)
}

function RangeControls({ config, histogram, min, max, onValueCommit }: RangeFilterProps) {
  const { stops } = config
  const floor = stops[0]
  const ceiling = stops[stops.length - 1]
  const bars = stops.slice(1).map((stop, index) => [stops[index], stop] as const)
  const [previewed, setPreviewed] = useState<Range | null>(null)
  const { dragged, handlers } = useChunkDrag(bars, selectBars)
  const value = dragged ?? previewed ?? [min ?? floor, max ?? ceiling]

  function clamp(bound: number) {
    return Math.min(ceiling, Math.max(floor, bound))
  }

  const positions = value.map((bound) => toPosition(bound, stops) * sliderResolution)

  function snap(moved: readonly number[]): Range {
    const [low, high] = moved.map((position, index) => position === positions[index]
      ? value[index]
      : clamp(roundTo(fromPosition(position / sliderResolution, stops), config.step)))
    return [low, high]
  }

  function commit([low, high]: Range) {
    setPreviewed(null)
    onValueCommit(low <= floor ? undefined : low, high === ceiling ? undefined : high)
  }

  function selectBars([low, high]: Range) {
    commit(low === (min ?? floor) && high === (max ?? ceiling) ? [floor, ceiling] : [low, high])
  }

  function commitBound(index: 0 | 1, next: number) {
    const rounded = roundTo(next, config.precision)
    const bounded = config.overflowMax ? Math.max(floor, rounded) : clamp(rounded)
    if (index === 0) {
      commit([bounded, max === undefined ? ceiling : Math.max(bounded, max)])
    } else {
      commit([Math.min(bounded, value[0]), bounded])
    }
  }

  function stepThumb(event: KeyboardEvent<HTMLInputElement>, index: 0 | 1) {
    const direction = stepKeys[event.key]
    if (!direction) {
      return
    }
    event.preventDefault()
    const size = event.shiftKey || event.key.startsWith('Page') ? config.largeStep : config.step
    const moved = value[index] + direction * size
    commitBound(index, index === 0 ? Math.min(moved, value[1]) : Math.max(moved, value[0]))
  }

  return (
    <span className={styles['range-controls']}>
      <RangeInput config={config} index={0} value={value[0]} onCommit={(next) => commitBound(0, next)} />
      <span className={styles['range-scale']}>
        <RangeBars bars={bars} histogram={histogram} value={value} handlers={handlers} />
        <Slider.Root
          className={styles['range-slider']}
          value={positions}
          min={0}
          max={sliderResolution}
          step={1}
          thumbCollisionBehavior="none"
          thumbAlignment="center"
          onValueChange={(moved) => setPreviewed(snap(moved))}
          onValueCommitted={(moved) => commit(snap(moved))}
        >
          <Slider.Control className={styles['range-slider-control']}>
            <Slider.Track className={styles['range-slider-track']}>
              {([0, 1] as const).map((index) => (
                <Slider.Thumb
                  key={index}
                  className={styles['range-slider-thumb']}
                  index={index}
                  getAriaLabel={() => `${config.label} ${index === 0 ? 'minimum' : 'maximum'}`}
                  getAriaValueText={() => config.formatValue(value[index])}
                  onKeyDown={(event) => stepThumb(event, index)}
                />
              ))}
            </Slider.Track>
          </Slider.Control>
        </Slider.Root>
        <span className={styles['range-labels']} aria-hidden="true">
          {stops.map((stop, index) => index % labelInterval === 0 ? (
            <span
              key={stop}
              data-in-range={(stop >= value[0] && stop <= value[1]) || undefined}
              style={{ left: `${index / bars.length * 100}%` }}
            >
              {config.formatLabel(stop)}
            </span>
          ) : null)}
        </span>
      </span>
      <RangeInput config={config} index={1} value={value[1]} onCommit={(next) => commitBound(1, next)} />
    </span>
  )
}

type RangeBarsProps = {
  bars: readonly Range[]
  histogram: Histogram | undefined
  value: Range
  handlers: ReturnType<typeof useChunkDrag>['handlers']
}

function RangeBars({ bars, histogram, value, handlers }: RangeBarsProps) {
  const counts = bars.map((bar) => histogram ? countBetween(bar, histogram) : 0)
  const peak = Math.max(1, ...counts)
  const heights = counts.map((count) => Math.max(minBarHeight, Math.sqrt(count / peak)))

  return (
    <span className={styles['range-bars']} {...handlers}>
      {bars.map(([low, high], index) => (
        <span key={low} className={styles['range-bar']} data-in-range={(low < value[1] && high > value[0]) || undefined}>
          <span>
            <SlopeDither
              previous={heights[index - 1] ?? heights[index]}
              height={heights[index]}
              next={heights[index + 1] ?? heights[index]}
            />
          </span>
        </span>
      ))}
    </span>
  )
}

type RangeInputProps = {
  config: RangeFilterConfig
  index: 0 | 1
  value: number
  onCommit: (value: number) => void
}

function RangeInput({ config, index, value, onCommit }: RangeInputProps) {
  const [draft, setDraft] = useState<string | null>(null)
  const ceiling = config.stops[config.stops.length - 1]
  const bound = index === 0 ? config.stops[0] : ceiling
  const ceilingText = config.formatValue(ceiling)
  const ceilingPlaceholder = config.overflowMax ? `${config.formatLabel(ceiling)}+` : ceilingText
  const width = Math.max(ceilingText.length, ceilingPlaceholder.length)

  function editDraft(text: string) {
    const next = text.replace(',', '.')
    if (config.inputPattern.test(next)) {
      setDraft(next)
    }
  }

  function commitDraft() {
    if (draft === null) {
      return
    }
    const parsed = draft.trim() ? config.parseValue(draft) : bound
    setDraft(null)
    if (parsed !== null) {
      onCommit(parsed)
    }
  }

  return (
    <input
      className={styles['range-input']}
      style={{ width: `${width}ch` }}
      type="text"
      inputMode={config.inputMode ?? 'decimal'}
      autoComplete="off"
      spellCheck={false}
      aria-label={`${config.label} ${index === 0 ? 'minimum' : 'maximum'}`}
      placeholder={index === 0 ? config.formatValue(bound) : ceilingPlaceholder}
      value={draft ?? (value === bound ? '' : config.formatValue(value))}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => editDraft(event.currentTarget.value)}
      onBlur={() => {
        commitDraft()
        window.getSelection()?.removeAllRanges()
      }}
      onKeyDown={(event) => {
        if (event.key === 'Enter') {
          event.preventDefault()
          commitDraft()
        } else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
          event.preventDefault()
          setDraft(null)
          onCommit(value + (event.key === 'ArrowUp' ? 1 : -1) * (event.shiftKey ? config.largeStep : config.step))
        }
      }}
    />
  )
}
