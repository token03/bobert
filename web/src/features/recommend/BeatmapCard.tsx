import { ArrowSquareOut, Check, Clock, Copy, Metronome, Pause, Play, MagnifyingGlass, Star } from '@phosphor-icons/react'
import { useState } from 'react'
import type { FocusEvent, KeyboardEvent, MouseEvent, ReactNode } from 'react'
import { displayArtist, displayTitle, formatCount, formatDate, formatDifficultyStat, formatFixedNumber, formatLength, formatMatch, formatNumber, statusLabel } from '../../shared/format'
import { Stat } from '../../shared/ui/Stat'
import type { BeatmapMetadata, ModCombo } from '../../shared/types'
import { beatmapUrl, cardCoverUrl, coverUrl, userUrl } from '../../shared/urls'
import { DunesDither } from './Dither'
import { moddedStats } from './modStats'
import styles from './BeatmapCard.module.css'

type CardProps = {
  beatmap: BeatmapMetadata
  mods: ModCombo
  onCopy: (beatmapId: number) => Promise<void>
  onPlayPreview: (beatmap: BeatmapMetadata) => Promise<void>
  activePreviewSetId: number | null
  isPreviewPlaying: boolean
}

type ResultBeatmapCardProps = CardProps & {
  showMatch: boolean
  onSearch: (beatmap: BeatmapMetadata) => Promise<void>
  isLoading: boolean
}

function useCardLink(beatmap: BeatmapMetadata) {
  const [copied, setCopied] = useState(false)
  const openBeatmap = () => window.open(beatmapUrl(beatmap), '_blank', 'noreferrer')

  return {
    copied,
    setCopied,
    linkProps: {
      role: 'link',
      tabIndex: 0,
      onClick: openBeatmap,
      onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
        if ((event.target as HTMLElement).closest('a, button')) {
          return
        }
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          openBeatmap()
        }
      },
      onMouseLeave: () => setCopied(false),
      onBlur: (event: FocusEvent<HTMLElement>) => {
        if (!event.currentTarget.contains(event.relatedTarget)) {
          setCopied(false)
        }
      },
    },
  }
}

export function SourceBeatmapCard({ beatmap, mods, onCopy, onPlayPreview, activePreviewSetId, isPreviewPlaying }: CardProps) {
  const { copied, setCopied, linkProps } = useCardLink(beatmap)

  return (
    <article
      className={`${styles['beatmap-card']} ${styles['source-card']} ${styles['clickable-card']}`}
      data-card-variant="source"
      {...linkProps}
    >
      <BeatmapCover
        className={`${styles['source-cover']} ${styles['cover-preview']}`}
        src={beatmap.beatmapset_id === null ? null : cardCoverUrl(beatmap.beatmapset_id)}
        beatmap={beatmap}
        isActive={isPreviewPlaying && activePreviewSetId === beatmap.beatmapset_id}
        onPlayPreview={onPlayPreview}
      />

      <div className={`${styles['beatmap-card-content']} ${styles['source-content']}`}>
        <BeatmapSummary className={styles['source-copy']} beatmap={beatmap} />

        <div className={styles['source-meta']}>
          <CreatorLink beatmap={beatmap} />
          <StatusLabel beatmap={beatmap} date={beatmap.ranked_date ? formatDate(beatmap.ranked_date) : null} />
        </div>

        <BeatmapStats beatmap={beatmap} mods={mods}>
          <CardActions beatmap={beatmap} onCopy={onCopy} copied={copied} onCopiedChange={setCopied} />
        </BeatmapStats>
      </div>
    </article>
  )
}

export function ResultBeatmapCard({ beatmap, mods, showMatch, onCopy, onSearch, isLoading, onPlayPreview, activePreviewSetId, isPreviewPlaying }: ResultBeatmapCardProps) {
  const { copied, setCopied, linkProps } = useCardLink(beatmap)

  return (
    <article className={`${styles['beatmap-card']} ${styles['beatmap-card-result']} ${styles['beatmap-row']} ${styles['clickable-card']}`} {...linkProps}>
      <BeatmapCover
        className={styles['cover-preview']}
        src={beatmap.beatmapset_id === null ? null : coverUrl(beatmap.beatmapset_id)}
        lazy
        beatmap={beatmap}
        isActive={isPreviewPlaying && activePreviewSetId === beatmap.beatmapset_id}
        onPlayPreview={onPlayPreview}
      />

      <div className={`${styles['beatmap-card-content']} ${styles['map-content']}`}>
        <div className={styles['map-main']}>
          <div className={styles['result-summary']}>
            <BeatmapSummary className={styles['result-copy']} beatmap={beatmap} />
            <div className={styles['result-meta']}>
              <CreatorLink beatmap={beatmap} />
              <div className={styles['result-meta-slot']}>
                <div className={styles['result-meta-details']}>
                  {!showMatch && 'difficulties' in beatmap ? (
                    <span className={styles['match-score']}>
                      {formatFixedNumber(beatmap.difficulties[mods]?.pp ?? null, 0)}pp <span className={styles['pp-grade']}>for SS</span>
                    </span>
                  ) : 'score' in beatmap ? (
                    <span className={styles['match-score']}>{formatMatch(beatmap.score)} match</span>
                  ) : beatmap.play_count != null ? (
                    <span className={styles['match-score']}>{formatCount(beatmap.play_count)} plays</span>
                  ) : null}
                  <StatusLabel beatmap={beatmap} date={beatmap.ranked_date?.slice(0, 4) ?? null} />
                </div>
                <div className={styles['result-meta-actions']}>
                  <CardActions beatmap={beatmap} onCopy={onCopy} onSearch={onSearch} isLoading={isLoading} copied={copied} onCopiedChange={setCopied} />
                </div>
              </div>
            </div>
          </div>
        </div>

        <BeatmapStats beatmap={beatmap} mods={mods} />
      </div>
    </article>
  )
}

type BeatmapCoverProps = {
  className: string
  src: string | null
  lazy?: boolean
  beatmap: BeatmapMetadata
  isActive: boolean
  onPlayPreview: (beatmap: BeatmapMetadata) => Promise<void>
}

function BeatmapCover({ className, src, lazy = false, beatmap, isActive, onPlayPreview }: BeatmapCoverProps) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  const label = src === null ? 'No preview available' : isActive ? 'Pause preview' : 'Play preview'

  return (
    <button
      className={className}
      data-audio-active={isActive || undefined}
      type="button"
      disabled={src === null}
      onClick={(event) => {
        event.stopPropagation()
        void onPlayPreview(beatmap)
      }}
      aria-label={label}
      title={label}
    >
      {src === null || src === failedSrc ? <DunesDither seed={beatmap.beatmap_id} /> : (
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
      {src !== null ? (
        <span className={styles['cover-play-overlay']} aria-hidden="true">
          <span className={styles['cover-play-button']}>{isActive ? <Pause weight="fill" /> : <Play weight="fill" />}</span>
        </span>
      ) : null}
    </button>
  )
}

function BeatmapSummary({ className, beatmap }: { className: string; beatmap: BeatmapMetadata }) {
  return (
    <div className={className}>
      <div className={styles['map-title']}>{displayTitle(beatmap)}</div>
      <div className={styles['artist-line']}>by {displayArtist(beatmap)}</div>
      <div className={styles['version-line']}>{beatmap.version ?? 'Unknown difficulty'}</div>
    </div>
  )
}

type BeatmapStatsProps = {
  beatmap: BeatmapMetadata
  mods: ModCombo
  children?: ReactNode
}

function BeatmapStats({ beatmap, mods, children }: BeatmapStatsProps) {
  const stats = moddedStats(beatmap, mods)

  return (
    <div className={styles['stat-strip']}>
      <div className={`${styles['stat-row']} ${styles['stat-row-main']}`}>
        <Stat className={styles['stat-item']} label={<Star aria-label="Star" />} value={formatFixedNumber(stats.stars, 2)} featured />
        <Stat className={styles['stat-item']} label={<Clock aria-label="Length" />} value={formatLength(stats.length)} featured />
        <Stat className={styles['stat-item']} label={<Metronome aria-label="BPM" />} value={formatNumber(stats.bpm, 0)} featured />
      </div>
      <div className={styles['stat-side']}>
        <div className={`${styles['stat-row']} ${styles['stat-row-sub']}`}>
          {(beatmap.mode === 'std' || beatmap.mode === 'catch') && <Stat className={styles['stat-item']} label="AR" value={formatDifficultyStat(stats.ar)} />}
          {beatmap.mode !== 'taiko' && <Stat className={styles['stat-item']} label={beatmap.mode === 'mania' ? 'KY' : 'CS'} value={formatDifficultyStat(stats.cs)} />}
          <Stat className={styles['stat-item']} label="OD" value={formatDifficultyStat(stats.accuracy)} />
          <Stat className={styles['stat-item']} label="HP" value={formatDifficultyStat(stats.drain)} />
        </div>
        {children}
      </div>
    </div>
  )
}

type CardActionsProps = {
  beatmap: BeatmapMetadata
  onCopy: (beatmapId: number) => Promise<void>
  onSearch?: (beatmap: BeatmapMetadata) => Promise<void>
  isLoading?: boolean
  copied: boolean
  onCopiedChange: (copied: boolean) => void
}

function CardActions({ beatmap, onCopy, onSearch, isLoading = false, copied, onCopiedChange }: CardActionsProps) {
  return (
    <div className={styles['row-actions']} onClick={(event) => event.stopPropagation()}>
      {onSearch ? (
        <button
          type="button"
          disabled={isLoading}
          onClick={(event) => handleActionClick(event, () => onSearch(beatmap))}
          aria-label="Search similar"
          title="Search similar"
        >
          <MagnifyingGlass />
        </button>
      ) : null}
      <button
        type="button"
        className={styles['copy-action']}
        data-copied={copied || undefined}
        onClick={(event) =>
          handleActionClick(event, () => {
            onCopiedChange(true)
            return onCopy(beatmap.beatmap_id)
          })
        }
        aria-label={copied ? 'Beatmap ID copied' : 'Copy beatmap ID'}
        title={copied ? 'Copied' : 'Copy ID'}
      >
        <Copy className={styles['copy-action-icon']} />
        <Check className={styles['copy-check-icon']} />
      </button>
      <button className={styles['open-action']} type="button" onClick={(event) => handleActionClick(event, () => window.location.assign(`osu://b/${beatmap.beatmap_id}`))} aria-label="Open beatmap in osu!" title="Open in osu!">
        <ArrowSquareOut />
      </button>
    </div>
  )
}

function handleActionClick(event: MouseEvent<HTMLButtonElement>, action: () => void | Promise<void>) {
  event.stopPropagation()
  action()
}

function CreatorLink({ beatmap }: { beatmap: BeatmapMetadata }) {
  const creator = beatmap.creator ?? beatmap.user_id ?? 'unknown'

  return (
    <span className={styles['creator-credit']}>
      mapped by{' '}
      {beatmap.user_id ? (
        <a className={styles['mapper-link']} href={userUrl(beatmap.user_id)} target="_blank" rel="noreferrer" onClick={(event) => event.stopPropagation()}>
          {creator}
        </a>
      ) : creator}
    </span>
  )
}

function StatusLabel({ beatmap, date }: { beatmap: BeatmapMetadata; date: string | null }) {
  return (
    <span className={styles['status-label']}>
      {statusLabel(beatmap.status)}{date ? ` ${date}` : ''}
    </span>
  )
}
