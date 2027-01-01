import { useEffect, useEffectEvent, useRef } from 'react'
import type { CSSProperties } from 'react'
import type { BeatmapMetadata, ModCombo } from '../../shared/types'
import { ResultBeatmapCard } from './BeatmapCard'
import cardStyles from './BeatmapCard.module.css'
import styles from './ResultsList.module.css'

const preloadMargin = '1500px'

type ResultsListProps = {
  beatmaps: BeatmapMetadata[]
  mods: ModCombo
  showMatch: boolean
  onCopy: (beatmapId: number) => Promise<void>
  onSearch: (beatmap: BeatmapMetadata) => Promise<void>
  isLoading: boolean
  onPlayPreview: (beatmap: BeatmapMetadata) => Promise<void>
  activePreviewSetId: number | null
  isPreviewPlaying: boolean
}

export function ResultsList({ beatmaps, mods, showMatch, onCopy, onSearch, isLoading, onPlayPreview, activePreviewSetId, isPreviewPlaying }: ResultsListProps) {
  return (
    <div className={styles['result-list']}>
      {beatmaps.map((beatmap) => (
        <ResultBeatmapCard
          key={beatmap.beatmap_id}
          beatmap={beatmap}
          mods={mods}
          showMatch={showMatch}
          onCopy={onCopy}
          onSearch={onSearch}
          isLoading={isLoading}
          onPlayPreview={onPlayPreview}
          activePreviewSetId={activePreviewSetId}
          isPreviewPlaying={isPreviewPlaying}
        />
      ))}
    </div>
  )
}

export function LoadMore({ isRateLimited, onReach }: { isRateLimited: boolean, onReach: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const reach = useEffectEvent(onReach)

  useEffect(() => {
    const observer = new IntersectionObserver((entries) => {
      if (entries.at(-1)!.isIntersecting) {
        reach()
      }
    }, { rootMargin: preloadMargin })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])

  return <div ref={ref}><LoadingResultsList count={4} isRateLimited={isRateLimited} /></div>
}

export function LoadingResultsList({ count = 100, isRateLimited }: { count?: number, isRateLimited: boolean }) {
  return (
    <>
      {isRateLimited ? <p className={styles['rate-limited']} role="status">slow down a little! loading more in a moment</p> : null}
      <div className={`${styles['result-list']} ${styles['loading-result-list']}`} role="status" aria-label="Loading recommendations">
        {Array.from({ length: count }, (_, index) => (
          <div className={`${cardStyles['beatmap-card']} ${cardStyles['beatmap-card-result']} ${cardStyles['beatmap-row']}`} key={index} style={{ '--i': index } as CSSProperties} aria-hidden="true">
            <div className={`${cardStyles['cover-preview']} ${styles['loading-result-cover']}`} />
            <div className={`${cardStyles['beatmap-card-content']} ${cardStyles['map-content']}`}>
              <div className={cardStyles['map-main']}>
                <div className={cardStyles['result-summary']}>
                  <div className={`${cardStyles['result-copy']} ${styles['loading-result-copy']}`}>
                    <span className={`${styles['loading-result-line']} ${styles['loading-result-title']}`} />
                    <span className={`${styles['loading-result-line']} ${styles['loading-result-artist']}`} />
                    <span className={`${styles['loading-result-line']} ${styles['loading-result-version']}`} />
                  </div>
                  <div className={`${cardStyles['result-meta']} ${styles['loading-result-meta']}`}>
                    <span className={`${styles['loading-result-line']} ${styles['loading-result-creator']}`} />
                    <span className={`${styles['loading-result-line']} ${styles['loading-result-status']}`} />
                  </div>
                </div>
              </div>
              <div className={cardStyles['stat-strip']}>
                <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-main']}`}>
                  {Array.from({ length: 3 }, (_, stat) => (
                    <div key={stat} className={cardStyles['stat-item']}>
                      <span className={`${styles['loading-result-stat']} ${styles['loading-result-stat-icon']}`} />
                      <span className={`${styles['loading-result-stat']} ${styles['loading-result-stat-main']}`} />
                    </div>
                  ))}
                </div>
                <div className={cardStyles['stat-side']}>
                  <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-sub']}`}>
                    {Array.from({ length: 4 }, (_, stat) => (
                      <div key={stat} className={cardStyles['stat-item']}>
                        <span className={`${styles['loading-result-stat']} ${styles['loading-result-stat-label']}`} />
                        <span className={`${styles['loading-result-stat']} ${styles['loading-result-stat-sub']}`} />
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </>
  )
}
