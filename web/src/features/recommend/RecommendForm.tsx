import { useEffect, useEffectEvent, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Popover } from '@base-ui/react/popover'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { X, XCircle } from '@phosphor-icons/react'
import { modeFromUrl, parseBeatmapIds } from '../../shared/beatmapIds'
import { fetchHistograms } from '../../shared/api'
import type { BeatmapMetadata, Mode, ModCombo } from '../../shared/types'
import { BeatmapSearch } from '../search/BeatmapSearch'
import { lookupBeatmapTitle } from '../search/searchClient'
import { DateFilter } from './DateFilter'
import { clearFilters, maxBeatmaps } from './filters'
import type { RecommendSearch } from './filters'
import { ModSelector } from './ModSelector'
import { KeyFilter, RangeFilter } from './RangeFilter'
import { histogramStops, playedRange, rangeFilters } from './rangeFilters'
import type { RangeFilterConfig } from './rangeFilters'
import { StatusFilter } from './StatusFilter'
import styles from './RecommendForm.module.css'

type RecommendFormProps = {
  search: RecommendSearch
  mods: ModCombo
  showMatch: boolean
  playedPp: readonly number[] | undefined
  sources: BeatmapMetadata[]
  unavailableBeatmapId: number | null
  actions: ReactNode
  onModsChange: (mods: ModCombo) => void
  onShowMatchChange: (showMatch: boolean) => void
  onFiltersChange: (search: RecommendSearch) => void
  onBeatmapsChange: (search: RecommendSearch) => void
  onSubmit: (search: RecommendSearch) => void
  onReset: (search: RecommendSearch) => void
}

export function RecommendForm({ search, mods, showMatch, playedPp, sources, unavailableBeatmapId, actions, onModsChange, onShowMatchChange, onFiltersChange, onBeatmapsChange, onSubmit, onReset }: RecommendFormProps) {
  const [beatmapDraft, setBeatmapDraft] = useState('')
  const [beatmapInputError, setBeatmapInputError] = useState<string | null>(null)
  const beatmapTokensRef = useRef<HTMLSpanElement>(null)
  const beatmapIds = parseBeatmapIds(search.beatmap) ?? []

  function withBeatmaps(ids: number[]): RecommendSearch {
    return { ...search, beatmap: ids.join(',') }
  }

  function addBeatmaps(value: string, append: boolean) {
    const pasted = parseBeatmapIds(value)
    if (!pasted) {
      return null
    }
    const mode = modeFromUrl(value) ?? search.mode
    const ids = [...new Set([...(append && mode === search.mode ? beatmapIds : []), ...pasted])]
    if (ids.length > maxBeatmaps) {
      setBeatmapInputError(`Use up to ${maxBeatmaps} beatmaps.`)
      return false
    }
    setBeatmapDraft('')
    setBeatmapInputError(null)
    window.requestAnimationFrame(() => {
      const tokens = beatmapTokensRef.current
      if (tokens) {
        tokens.scrollLeft = tokens.scrollWidth
      }
    })
    return { ...withBeatmaps(ids), mode }
  }

  function searchPastedBeatmaps(value: string, append: boolean) {
    const next = addBeatmaps(value, append)
    if (next) {
      onSubmit(next)
    }
    return next !== null
  }

  function removeBeatmaps(ids: number[]) {
    setBeatmapInputError(null)
    onBeatmapsChange(withBeatmaps(ids))
  }

  function resetForm() {
    setBeatmapDraft('')
    setBeatmapInputError(null)
    onReset(clearFilters(search))
  }

  const handleWindowPaste = useEffectEvent((value: string) => searchPastedBeatmaps(value, false))

  useEffect(() => {
    function pasteSearch(event: ClipboardEvent) {
      const target = event.target

      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        (target instanceof HTMLElement && target.isContentEditable) ||
        window.getSelection()?.toString()
      ) {
        return
      }

      if (handleWindowPaste(event.clipboardData?.getData('text') ?? '')) {
        event.preventDefault()
      }
    }

    window.addEventListener('paste', pasteSearch)
    return () => window.removeEventListener('paste', pasteSearch)
  }, [])

  return (
    <form
      className={styles['control-panel']}
      onSubmit={(event) => {
        event.preventDefault()
      }}
    >
      <div className={styles['primary-controls']}>
        <div className={styles['search-row']}>
          <div className={`${styles.field} ${styles['beatmap-field']} ${styles['search-field']}`}>
            <label className={styles['sr-only']} htmlFor="beatmap">Search</label>
            <span className={styles['input-with-status']}>
              <span className={styles['search-pill']} data-error={Boolean(beatmapInputError)}>
                {beatmapIds.length ? (
                  <span ref={beatmapTokensRef} className={styles['beatmap-tokens']} role="list" aria-label="Source beatmaps">
                    {beatmapIds.map((beatmapId) => (
                      <BeatmapToken
                        key={beatmapId}
                        beatmapId={beatmapId}
                        mode={search.mode}
                        source={sources.find((source) => source.beatmap_id === beatmapId)}
                        unavailable={beatmapId === unavailableBeatmapId}
                        onRemove={() => removeBeatmaps(beatmapIds.filter((id) => id !== beatmapId))}
                      />
                    ))}
                  </span>
                ) : null}
                <span className={styles['search-entry']} data-search-anchor>
                  <BeatmapSearch
                    mode={search.mode}
                    query={beatmapDraft}
                    hasSelection={beatmapIds.length > 0}
                    onQuery={(value) => {
                      setBeatmapDraft(value)
                      setBeatmapInputError(null)
                    }}
                    onSelect={(value) => { searchPastedBeatmaps(value, true) }}
                    onRemoveLast={() => {
                      if (beatmapIds.length) {
                        removeBeatmaps(beatmapIds.slice(0, -1))
                      }
                    }}
                  />
                </span>
              </span>
              {beatmapInputError ? (
                <>
                  <span id="beatmap-error" className={styles['sr-only']}>{beatmapInputError}</span>
                  <FieldErrorPopover label={beatmapInputError} />
                </>
              ) : null}
            </span>
          </div>
          {actions}
        </div>

        <FilterControls search={search} mods={mods} showMatch={showMatch} playedPp={playedPp} onModsChange={onModsChange} onShowMatchChange={onShowMatchChange} onFiltersChange={onFiltersChange} onReset={resetForm} />
      </div>
    </form>
  )
}

type FilterControlsProps = {
  search: RecommendSearch
  mods: ModCombo
  showMatch: boolean
  playedPp: readonly number[] | undefined
  onModsChange: (mods: ModCombo) => void
  onShowMatchChange: (showMatch: boolean) => void
  onFiltersChange: (search: RecommendSearch) => void
  onReset: () => void
}

export function FilterControls({ search, mods, showMatch, playedPp, onModsChange, onShowMatchChange, onFiltersChange, onReset }: FilterControlsProps) {
  const histograms = useQuery({
    queryKey: ['histograms', search.mode, mods],
    queryFn: () => fetchHistograms(search.mode, mods),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })

  function rangeScale(config: RangeFilterConfig) {
    const histogram = histograms.data?.[config.stat]
    if (config.key === 'pp' && playedPp?.length) {
      return playedRange(playedPp)
    }
    if (config.key === 'ar' && histogram) {
      return { stops: histogramStops(histogram), histogram }
    }
    return { stops: config.stops, histogram }
  }

  return (
    <div className={styles['filter-controls']}>
      <div className={styles['filter-list']}>
        {rangeFilters.map((config) => {
          if (config.key === 'ar' && search.mode !== 'std' && search.mode !== 'catch') return null
          if (config.key === 'cs' && search.mode === 'taiko') return null
          if (config.key === 'cs' && search.mode === 'mania') {
            return <KeyFilter key={config.key} min={search.minCs} max={search.maxCs} onValueCommit={(minCs, maxCs) => onFiltersChange({ ...search, minCs, maxCs })} />
          }
          const { stops, histogram } = rangeScale(config)
          return (
            <RangeFilter
              key={config.key}
              histogram={histogram}
              config={{ ...config, stops }}
              min={search[config.params[0]]}
              max={search[config.params[1]]}
              onValueCommit={(min, max) => onFiltersChange({
                ...search,
                [config.params[0]]: min,
                [config.params[1]]: max,
              })}
            />
          )
        })}

        <DateFilter minDate={search.minDate} maxDate={search.maxDate} onValueCommit={(range) => onFiltersChange({ ...search, ...range })} />
        <StatusFilter value={search.status} onValueCommit={(status) => onFiltersChange({ ...search, status })} />
      </div>

      <div className={styles['display-controls']}>
        <button type="button" aria-pressed={showMatch} aria-label="match %" title="match %" onClick={() => onShowMatchChange(!showMatch)}>%</button>
        <ModSelector value={mods} onValueChange={onModsChange} />
      </div>
      <button className={styles['reset-button']} type="button" onClick={onReset}>reset</button>
    </div>
  )
}

type BeatmapTokenProps = {
  mode: Mode
  beatmapId: number
  source: BeatmapMetadata | undefined
  unavailable: boolean
  onRemove: () => void
}

function BeatmapToken({ beatmapId, mode, source, unavailable, onRemove }: BeatmapTokenProps) {
  const catalog = useQuery({
    queryKey: ['beatmap-title', mode, beatmapId],
    queryFn: () => lookupBeatmapTitle(beatmapId, mode),
    staleTime: Infinity,
    retry: false,
  })
  const text = catalog.data ?? source?.title ?? `#${beatmapId}`

  return (
    <span className={styles['beatmap-token']} role="listitem" data-unavailable={unavailable || undefined} title={unavailable ? `Beatmap ${beatmapId} isn't available` : `Beatmap ${beatmapId}`}>
      <span className={styles['beatmap-token-label']}>{text}</span>
      <button type="button" onClick={onRemove} aria-label={`Remove ${text}`}>
        <X />
      </button>
    </span>
  )
}

function FieldErrorPopover({ label }: { label: string }) {
  return (
    <Popover.Root defaultOpen defaultTriggerId="beatmap-error-trigger">
      <Popover.Trigger id="beatmap-error-trigger" className={styles['field-error-icon']} type="button" openOnHover delay={0} aria-label={label}>
        <XCircle />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner className={styles['field-error-positioner']} side="top" align="end" sideOffset={8}>
          <Popover.Popup className={styles['field-error-popover']} initialFocus={false} role="alert">
            <Popover.Description>{label}</Popover.Description>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}
