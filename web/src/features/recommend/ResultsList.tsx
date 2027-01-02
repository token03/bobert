import { useEffect, useEffectEvent, useRef } from 'react'
import type { ComponentProps, CSSProperties } from 'react'
import type { BeatmapMetadata } from '../../shared/types'
import { ResultCard } from './BeatmapCard'
import cardStyles from './BeatmapCard.module.css'
import styles from './ResultsList.module.css'

const preloadMargin = '1500px'

type ResultsListProps = Omit<ComponentProps<typeof ResultCard>, 'beatmap'> & {
  beatmaps: BeatmapMetadata[]
}

export function ResultsList({ beatmaps, ...props }: ResultsListProps) {
  return (
    <div className={styles['result-list']}>
      {beatmaps.map((beatmap) => <ResultCard key={beatmap.beatmap_id} beatmap={beatmap} {...props} />)}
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

  return <div ref={ref}><LoadingResults count={4} isRateLimited={isRateLimited} /></div>
}

export function LoadingResults({ count = 100, isRateLimited }: { count?: number, isRateLimited: boolean }) {
  return (
    <>
      {isRateLimited ? <p className={styles['rate-limited']} role="status">slow down a little! loading more in a moment</p> : null}
      <div className={`${styles['result-list']} ${styles['loading-list']}`} role="status" aria-label="Loading recommendations">
        {Array.from({ length: count }, (_, index) => (
          <div className={`${cardStyles['beatmap-card']} ${cardStyles['result-card']}`} key={index} style={{ '--i': index } as CSSProperties} aria-hidden="true">
            <LoadingCardBody />
          </div>
        ))}
      </div>
    </>
  )
}

export function LoadingSource() {
  return (
    <div className={`${cardStyles['beatmap-card']} ${cardStyles['source-card']} ${styles['loading-source']}`} aria-hidden="true">
      <LoadingCardBody />
    </div>
  )
}

function LoadingCardBody() {
  return (
    <>
      <div className={`${cardStyles['cover']} ${styles['loading-cover']}`} />
      <div className={cardStyles['card-content']}>
        <div className={`${cardStyles['map-copy']} ${styles['loading-copy']}`}>
          <LoadingLine width="min(72%, 300px)" height={10} />
          <LoadingLine width="min(48%, 190px)" />
          <LoadingLine width="min(34%, 130px)" soft />
        </div>
        <div className={`${cardStyles['map-meta']} ${styles['loading-meta']}`}>
          <LoadingLine width="88px" />
          <LoadingLine width="60px" soft />
        </div>
        <div className={cardStyles['stat-strip']}>
          <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-main']}`}>
            {Array.from({ length: 3 }, (_, stat) => (
              <div key={stat} className={cardStyles['stat-item']}>
                <LoadingLine width="12px" height={12} soft />
                <LoadingLine width="5ch" height={12} />
              </div>
            ))}
          </div>
          <div className={cardStyles['stat-side']}>
            <div className={`${cardStyles['stat-row']} ${cardStyles['stat-row-sub']}`}>
              {Array.from({ length: 4 }, (_, stat) => (
                <div key={stat} className={cardStyles['stat-item']}>
                  <LoadingLine width="2ch" soft />
                  <LoadingLine width="3ch" height={10} />
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </>
  )
}

function LoadingLine({ width, height = 8, soft = false }: { width: string, height?: number, soft?: boolean }) {
  return <span className={styles['loading-line']} data-soft={soft || undefined} style={{ width, height }} />
}
