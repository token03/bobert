import { useEffect, useRef, useState } from 'react'
import { CaretDown } from '@phosphor-icons/react'
import { displayTitle, formatFixedNumber } from '../../shared/format'
import type { BeatmapMetadata, ModCombo } from '../../shared/types'
import { coverUrl } from '../../shared/urls'
import { DiagonalDither, DunesDither } from './Dither'
import styles from './PlayGroupTabs.module.css'

export type PlayGroup = {
  label: string
  mods: ModCombo | undefined
  beatmaps: BeatmapMetadata[]
}

type PlayGroupTabsProps = {
  groups: PlayGroup[]
  selected: number | 'random'
  onSelect: (selected: number | 'random') => void
  onSearch: (beatmap: BeatmapMetadata, group: number) => void
}

type PlayGroupTileProps = {
  group: PlayGroup
  selected: boolean
  onSelect: () => void
  onSearch: (beatmap: BeatmapMetadata) => void
}

const collapsedCovers = 12

function beatmapLabel(beatmap: BeatmapMetadata) {
  return `${displayTitle(beatmap)} [${beatmap.version}] · ${formatFixedNumber(beatmap.stars, 2)}★`
}

function PlayGroupTile({ group, selected, onSelect, onSearch }: PlayGroupTileProps) {
  const tileRef = useRef<HTMLDivElement>(null)
  const [expanded, setExpanded] = useState(false)
  const [showAllCovers, setShowAllCovers] = useState(false)

  useEffect(() => {
    if (!expanded) return
    function closeOnPressOutside(event: PointerEvent) {
      if (!tileRef.current?.contains(event.target as Node)) setExpanded(false)
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') setExpanded(false)
    }
    document.addEventListener('pointerdown', closeOnPressOutside)
    document.addEventListener('keydown', closeOnEscape)
    return () => {
      document.removeEventListener('pointerdown', closeOnPressOutside)
      document.removeEventListener('keydown', closeOnEscape)
    }
  }, [expanded])

  function select() {
    setExpanded(false)
    onSelect()
  }

  return (
    <div
      ref={tileRef}
      className={styles['group-tile']}
      data-expanded={expanded || undefined}
      onPointerLeave={(event) => {
        if (event.pointerType === 'mouse') setExpanded(false)
      }}
    >
      <div className={styles['group-covers']} aria-hidden={!expanded}>
        {group.beatmaps.slice(0, showAllCovers ? undefined : collapsedCovers).map((beatmap) => (
          <button
            key={beatmap.beatmap_id}
            type="button"
            tabIndex={expanded ? undefined : -1}
            aria-label={`Search similar to ${beatmapLabel(beatmap)}`}
            title={expanded ? beatmapLabel(beatmap) : undefined}
            style={beatmap.beatmapset_id === null ? undefined : { backgroundImage: `url(${coverUrl(beatmap.beatmapset_id)})` }}
            onClick={() => (expanded ? onSearch(beatmap) : select())}
          >
            {beatmap.beatmapset_id === null ? <DunesDither seed={beatmap.beatmap_id} /> : null}
          </button>
        ))}
      </div>
      <div className={styles['group-footer']}>
        <button className={styles['group-name']} type="button" aria-pressed={selected} onClick={select}>{group.label}</button>
        <button
          className={styles['group-count']}
          type="button"
          aria-expanded={expanded}
          onClick={() => {
            setShowAllCovers(true)
            setExpanded(!expanded)
          }}
        >
          {group.beatmaps.length} maps
          <CaretDown aria-hidden="true" />
        </button>
      </div>
    </div>
  )
}

export function PlayGroupTabs({ groups, selected, onSelect, onSearch }: PlayGroupTabsProps) {
  return (
    <div className={styles['group-picker']} role="group" aria-label="top plays">
      {groups.map((group, index) => (
        <PlayGroupTile
          key={index}
          group={group}
          selected={index === selected}
          onSelect={() => onSelect(index)}
          onSearch={(beatmap) => onSearch(beatmap, index)}
        />
      ))}
      <button className={styles['random-tab']} type="button" aria-pressed={selected === 'random'} onClick={() => onSelect('random')}>
        <span className={styles['random-cover']}><DiagonalDither /></span>
        <span>random</span>
      </button>
    </div>
  )
}
