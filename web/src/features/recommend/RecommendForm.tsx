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
import { clearFilters, conflictingMod, histogramStops, maxBeatmaps, mods as allMods, playedRange, rangeFilters, statuses } from './filters'
import type { Mod, RangeFilterConfig, RecommendSearch } from './filters'
import { InlineFilter } from './InlineFilter'
import { KeyFilter, RangeFilter } from './RangeFilter'
import styles from './RecommendForm.module.css'

type FilterControlsProps = {
  search: RecommendSearch
  mods: ModCombo
  showMatch: boolean
  playedPp: readonly number[] | undefined
  onModsChange: (mods: ModCombo) => void
  onShowMatchChange: (showMatch: boolean) => void
  onFiltersChange: (search: RecommendSearch) => void
}

type RecommendFormProps = FilterControlsProps & {
  sources: BeatmapMetadata[]
  unavailableId: number | null
  actions: ReactNode
  onBeatmapsChange: (search: RecommendSearch) => void
  onSubmit: (search: RecommendSearch) => void
}

export function RecommendForm({ sources, unavailableId, actions, onBeatmapsChange, onSubmit, ...filterProps }: RecommendFormProps) {
  const { search, onFiltersChange } = filterProps
  const [draft, setDraft] = useState('')
  const [error, setError] = useState<string | null>(null)
  const tokensRef = useRef<HTMLSpanElement>(null)
  const beatmapIds = parseBeatmapIds(search.beatmap) ?? []

  function editDraft(value: string) {
    setDraft(value)
    setError(null)
  }

  function submitBeatmaps(value: string, append: boolean) {
    const added = parseBeatmapIds(value)
    if (!added) {
      return false
    }
    const mode = modeFromUrl(value) ?? search.mode
    const ids = [...new Set([...(append && mode === search.mode ? beatmapIds : []), ...added])]
    if (ids.length > maxBeatmaps) {
      setError(`Use up to ${maxBeatmaps} beatmaps.`)
      return true
    }
    editDraft('')
    window.requestAnimationFrame(() => tokensRef.current?.scrollTo({ left: tokensRef.current.scrollWidth }))
    onSubmit({ ...search, beatmap: ids.join(), mode })
    return true
  }

  function replaceBeatmaps(ids: number[]) {
    setError(null)
    onBeatmapsChange({ ...search, beatmap: ids.join() })
  }

  const handleWindowPaste = useEffectEvent((value: string) => submitBeatmaps(value, false))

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
    <form className={styles['control-panel']} onSubmit={(event) => event.preventDefault()}>
      <div className={styles['search-row']}>
        <div className={styles['search-field']}>
          <label className={styles['sr-only']} htmlFor="beatmap">Search</label>
          <span className={styles['search-pill']} data-error={error !== null}>
            {beatmapIds.length ? (
              <span ref={tokensRef} className={styles['beatmap-tokens']} role="list" aria-label="Source beatmaps">
                {beatmapIds.map((beatmapId) => (
                  <BeatmapToken
                    key={beatmapId}
                    beatmapId={beatmapId}
                    mode={search.mode}
                    source={sources.find((source) => source.beatmap_id === beatmapId)}
                    unavailable={beatmapId === unavailableId}
                    onRemove={() => replaceBeatmaps(beatmapIds.filter((id) => id !== beatmapId))}
                  />
                ))}
              </span>
            ) : null}
            <span className={styles['search-entry']} data-search-anchor>
              <BeatmapSearch
                mode={search.mode}
                query={draft}
                hasSelection={beatmapIds.length > 0}
                onQuery={editDraft}
                onSelect={(value) => { submitBeatmaps(value, true) }}
                onRemoveLast={() => {
                  if (beatmapIds.length) {
                    replaceBeatmaps(beatmapIds.slice(0, -1))
                  }
                }}
              />
            </span>
          </span>
          {error === null ? null : <FieldErrorPopover label={error} />}
        </div>
        {actions}
      </div>

      <div className={styles['filter-controls']}>
        <FilterControls {...filterProps} />
        <button
          className={styles['reset-button']}
          type="button"
          onClick={() => {
            editDraft('')
            onFiltersChange(clearFilters(search))
          }}
        >reset</button>
      </div>
    </form>
  )
}

function FilterControls({ search, mods, showMatch, playedPp, onModsChange, onShowMatchChange, onFiltersChange }: FilterControlsProps) {
  const histograms = useQuery({
    queryKey: ['histograms', search.mode, mods],
    queryFn: () => fetchHistograms(search.mode, mods),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })

  function rangeScale(config: RangeFilterConfig) {
    const histogram = histograms.data?.[config.stat ?? config.key]
    if (config.key === 'pp' && playedPp?.length) {
      return playedRange(playedPp)
    }
    if (config.key === 'ar' && histogram) {
      return { stops: histogramStops(histogram), histogram }
    }
    return { stops: config.stops, histogram }
  }

  return (
    <>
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
    </>
  )
}

type StatusFilterProps = {
  value: RecommendSearch['status']
  onValueCommit: (value: RecommendSearch['status']) => void
}

function StatusFilter({ value = [], onValueCommit }: StatusFilterProps) {
  function toggle(status: (typeof statuses)[number]) {
    const next = statuses.filter((option) => value.includes(option) !== (option === status))
    onValueCommit(next.length ? next : undefined)
  }

  return (
    <InlineFilter
      label="Status"
      name="status"
      value={value.length ? [value.join(', ')] : null}
      onClear={() => onValueCommit(undefined)}
    >
      <span className={styles['filter-options']} role="group" aria-label="Status">
        {statuses.map((status) => (
          <button key={status} className={styles['filter-option']} type="button" aria-pressed={value.includes(status)} onClick={() => toggle(status)}>
            {status}
          </button>
        ))}
      </span>
    </InlineFilter>
  )
}

type ModSelectorProps = {
  value: ModCombo
  onValueChange: (value: ModCombo) => void
}

const buttonOrder: readonly Mod[] = ['hd', 'dt', 'hr', 'ez', 'ht', 'fl']

function ModSelector({ value, onValueChange }: ModSelectorProps) {
  function toggle(toggled: Mod) {
    const combo = allMods.filter((mod) => mod === toggled
      ? !value.includes(mod)
      : value.includes(mod) && mod !== conflictingMod[toggled])
    onValueChange((combo.join('') || 'nm') as ModCombo)
  }

  return (
    <div className={styles['mod-controls']} role="group" aria-label="Mods">
      <button type="button" aria-pressed={value === 'nm'} onClick={() => onValueChange('nm')}>nm</button>
      {buttonOrder.map((mod) => (
        <button key={mod} type="button" aria-pressed={value.includes(mod)} onClick={() => toggle(mod)}>{mod}</button>
      ))}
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
