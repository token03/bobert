import { Tabs } from '@base-ui/react/tabs'
import { ArrowSquareOut, Check, Clock, Copy, Metronome, Pause, Play, MagnifyingGlass, Star } from '@phosphor-icons/react'
import { useState } from 'react'
import type { ReactNode } from 'react'
import { difficultyStats, displayTitle, formatCount, formatFixedNumber, formatLength, formatMatch, statusLabel } from '../../shared/format'
import type { BeatmapMetadata, ModCombo } from '../../shared/types'
import { coverUrl, userUrl, wideCoverUrl } from '../../shared/urls'
import { DunesDither } from './Dither'
import { moddedStats } from './modStats'
import styles from './BeatmapCard.module.css'

type CardProps = {
  beatmap: BeatmapMetadata
  mods: ModCombo
  playingSetId: number | null
  onPlayPreview: (beatmap: BeatmapMetadata) => void
}

type ResultCardProps = CardProps & {
  showMatch: boolean
  onSearch: (beatmap: BeatmapMetadata) => void
}

export function ResultCard({ showMatch, onSearch, ...props }: ResultCardProps) {
  const { beatmap, mods } = props
  const highlight = !showMatch && 'difficulties' in beatmap
    ? <SsPp pp={beatmap.difficulties[mods]?.pp ?? null} />
    : 'score' in beatmap
      ? `${formatMatch(beatmap.score)} match`
      : beatmap.play_count !== null ? `${formatCount(beatmap.play_count)} plays` : null

  return (
    <article className={`${styles['beatmap-card']} ${styles['result-card']}`}>
      <CardBody {...props} cover={coverUrl} lazy highlight={highlight} onSearch={onSearch} />
    </article>
  )
}

export function SourceCard(props: CardProps) {
  const { beatmap, mods } = props
  const pp = 'difficulties' in beatmap ? beatmap.difficulties[mods]?.pp ?? null : null

  return (
    <article className={`${styles['beatmap-card']} ${styles['source-card']}`}>
      <CardBody {...props} cover={wideCoverUrl} highlight={pp === null ? null : <SsPp pp={pp} />} />
    </article>
  )
}

type SourcePagerProps = Omit<CardProps, 'beatmap'> & {
  beatmaps: BeatmapMetadata[]
  selected: BeatmapMetadata
  onSelect: (beatmapId: number) => void
}

export function SourcePager({ beatmaps, selected, onSelect, ...props }: SourcePagerProps) {
  const card = <SourceCard key={selected.beatmap_id} beatmap={selected} {...props} />

  if (beatmaps.length < 2) {
    return card
  }

  return (
    <Tabs.Root className={styles['source-pager']} value={selected.beatmap_id} onValueChange={onSelect}>
      <Tabs.Panel className={styles['source-panel']} value={selected.beatmap_id}>{card}</Tabs.Panel>
      <Tabs.List className={styles['source-tabs']} activateOnFocus aria-label="Source beatmaps">
        {beatmaps.map((source, index) => (
          <Tabs.Tab
            className={styles['source-tab']}
            key={source.beatmap_id}
            value={source.beatmap_id}
            aria-label={`Source ${index + 1} of ${beatmaps.length}: ${displayTitle(source)}`}
            title={displayTitle(source)}
          />
        ))}
      </Tabs.List>
    </Tabs.Root>
  )
}

type CardBodyProps = CardProps & {
  cover: (beatmapsetId: number) => string
  lazy?: boolean
  highlight: ReactNode
  onSearch?: (beatmap: BeatmapMetadata) => void
}

function CardBody({ beatmap, mods, cover, lazy = false, highlight, playingSetId, onPlayPreview, onSearch }: CardBodyProps) {
  const { beatmapset_id: setId, user_id: userId } = beatmap
  const creator = beatmap.creator ?? userId ?? 'unknown'
  const year = beatmap.ranked_date?.slice(0, 4)

  return (
    <>
      <a className={styles['card-link']} href={beatmap.url} target="_blank" rel="noreferrer" aria-label={displayTitle(beatmap)} />
      <Cover
        src={setId === null ? null : cover(setId)}
        lazy={lazy}
        seed={beatmap.beatmap_id}
        isPlaying={setId !== null && playingSetId === setId}
        onPlay={() => onPlayPreview(beatmap)}
      />
      <div className={styles['card-content']}>
        <div className={styles['map-copy']}>
          <div className={styles['map-title']}>{displayTitle(beatmap)}</div>
          <div className={styles['artist-line']}>by {beatmap.artist ?? 'Unknown artist'}</div>
          <div className={styles['version-line']}>{beatmap.version ?? 'Unknown difficulty'}</div>
        </div>
        <div className={styles['map-meta']}>
          <span className={styles['creator-credit']}>
            mapped by{' '}
            {userId ? <a className={styles['mapper-link']} href={userUrl(userId)} target="_blank" rel="noreferrer">{creator}</a> : creator}
          </span>
          <div className={styles['meta-slot']}>
            <div className={styles['meta-details']}>
              {highlight === null ? null : <span className={styles['match-score']}>{highlight}</span>}
              <span className={styles['status-label']}>{statusLabel(beatmap.status)}{year ? ` ${year}` : ''}</span>
            </div>
            <CardActions beatmap={beatmap} onSearch={onSearch} />
          </div>
        </div>
        <Stats beatmap={beatmap} mods={mods} />
      </div>
    </>
  )
}

function SsPp({ pp }: { pp: number | null }) {
  return <>{formatFixedNumber(pp, 0)}pp <span className={styles['pp-grade']}>for SS</span></>
}

type CoverProps = {
  src: string | null
  lazy: boolean
  seed: number
  isPlaying: boolean
  onPlay: () => void
}

function Cover({ src, lazy, seed, isPlaying, onPlay }: CoverProps) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  const label = src === null ? 'No preview available' : isPlaying ? 'Pause preview' : 'Play preview'

  return (
    <button
      className={styles['cover']}
      data-playing={isPlaying || undefined}
      type="button"
      disabled={src === null}
      onClick={onPlay}
      aria-label={label}
      title={label}
    >
      {src === null || src === failedSrc ? <DunesDither seed={seed} /> : (
        <img
          key={src}
          src={src}
          alt=""
          loading={lazy ? 'lazy' : undefined}
          decoding="async"
          onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
          onError={() => setFailedSrc(src)}
        />
      )}
      {src === null ? null : (
        <span className={styles['play-icon']} aria-hidden="true">{isPlaying ? <Pause weight="fill" /> : <Play weight="fill" />}</span>
      )}
    </button>
  )
}

type CardActionsProps = {
  beatmap: BeatmapMetadata
  onSearch?: (beatmap: BeatmapMetadata) => void
}

function CardActions({ beatmap, onSearch }: CardActionsProps) {
  const [copied, setCopied] = useState(false)

  async function copyId() {
    await navigator.clipboard.writeText(String(beatmap.beatmap_id))
    setCopied(true)
  }

  return (
    <div className={styles['card-actions']} onMouseLeave={() => setCopied(false)} onBlur={() => setCopied(false)}>
      {onSearch ? (
        <button type="button" onClick={() => onSearch(beatmap)} aria-label="Search similar" title="Search similar">
          <MagnifyingGlass />
        </button>
      ) : null}
      <button
        type="button"
        className={styles['copy-action']}
        data-copied={copied || undefined}
        onClick={() => { void copyId() }}
        aria-label={copied ? 'Beatmap ID copied' : 'Copy beatmap ID'}
        title={copied ? 'Copied' : 'Copy ID'}
      >
        <Copy />
        <Check />
      </button>
      <button className={styles['open-action']} type="button" onClick={() => window.location.assign(`osu://b/${beatmap.beatmap_id}`)} aria-label="Open beatmap in osu!" title="Open in osu!">
        <ArrowSquareOut />
      </button>
    </div>
  )
}

function Stats({ beatmap, mods }: { beatmap: BeatmapMetadata, mods: ModCombo }) {
  const { stars, length, bpm, ar, cs, accuracy: od, drain: hp } = moddedStats(beatmap, mods)

  return (
    <div className={styles['stat-strip']}>
      <div className={`${styles['stat-row']} ${styles['stat-row-main']}`}>
        <Stat label={<Star aria-label="Star" />} value={formatFixedNumber(stars, 2)} />
        <Stat label={<Clock aria-label="Length" />} value={formatLength(length)} />
        <Stat label={<Metronome aria-label="BPM" />} value={formatFixedNumber(bpm, 0)} />
      </div>
      <div className={styles['stat-side']}>
        <div className={`${styles['stat-row']} ${styles['stat-row-sub']}`}>
          {difficultyStats(beatmap.mode, { ar, cs, od, hp }).map(({ label, value }) => <Stat key={label} label={label} value={value} />)}
        </div>
      </div>
    </div>
  )
}

function Stat({ label, value }: { label: ReactNode, value: string }) {
  return (
    <div className={styles['stat-item']}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}
