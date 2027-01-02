import { MagnifyingGlass, Pause, Play, SpeakerHigh, SpeakerLow, SpeakerX } from '@phosphor-icons/react'
import { useEffect, useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import { displayTitle } from '../../shared/format'
import type { BeatmapMetadata } from '../../shared/types'
import { previewUrl } from '../../shared/urls'
import styles from './AudioPreview.module.css'

const hideDelay = 3000

function progressStyle(progress: number) {
  return { '--range-progress': `${progress * 100}%` } as CSSProperties
}

export function useAudioPreview(onSearch: (beatmap: BeatmapMetadata) => void) {
  const audioRef = useRef<HTMLAudioElement>(null)
  const progressRef = useRef<HTMLInputElement>(null)
  const [beatmap, setBeatmap] = useState<BeatmapMetadata | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [duration, setDuration] = useState(0)
  const [volume, setVolume] = useState(0.25)
  const [muted, setMuted] = useState(false)
  const [visible, setVisible] = useState(false)
  const [interactions, setInteractions] = useState(0)
  const audibleVolume = muted ? 0 : volume
  const VolumeIcon = audibleVolume === 0 ? SpeakerX : audibleVolume < 0.5 ? SpeakerLow : SpeakerHigh

  useEffect(() => {
    if (isPlaying) return
    const timer = window.setTimeout(() => setVisible(false), hideDelay)
    return () => window.clearTimeout(timer)
  }, [isPlaying, interactions])

  useEffect(() => {
    let frame = 0
    function showProgress() {
      const { currentTime } = audioRef.current!
      const input = progressRef.current
      if (input) {
        input.value = String(currentTime)
        input.style.setProperty('--range-progress', `${duration ? currentTime / duration * 100 : 0}%`)
      }
      if (isPlaying) {
        frame = window.requestAnimationFrame(showProgress)
      }
    }
    showProgress()
    return () => window.cancelAnimationFrame(frame)
  }, [isPlaying, duration])

  function show() {
    setVisible(true)
    setInteractions((count) => count + 1)
  }

  function play() {
    audioRef.current!.play().catch(console.error)
  }

  function togglePlay() {
    show()
    if (audioRef.current!.paused) {
      play()
    } else {
      audioRef.current!.pause()
    }
  }

  function playPreview(selected: BeatmapMetadata) {
    if (selected.beatmapset_id === beatmap?.beatmapset_id) {
      togglePlay()
      return
    }
    const audio = audioRef.current!
    setBeatmap(selected)
    setDuration(0)
    audio.src = previewUrl(selected.beatmapset_id!)
    audio.volume = volume
    show()
    play()
  }

  function changeVolume(next: number) {
    audioRef.current!.volume = next
    setVolume(next)
    setMuted(false)
  }

  const player = (
    <>
      <audio
        ref={audioRef}
        preload="none"
        muted={muted}
        onPlay={() => {
          setIsPlaying(true)
          setVisible(true)
        }}
        onPause={() => setIsPlaying(false)}
        onError={() => setIsPlaying(false)}
        onLoadedMetadata={(event) => setDuration(event.currentTarget.duration)}
      />
      {beatmap ? (
        <aside
          className={styles.player}
          data-visible={visible}
          aria-label={`Audio preview player for ${beatmap.title}`}
          onPointerDown={show}
          onFocus={show}
          onInput={show}
          onKeyDown={show}
        >
          <button type="button" className={styles.control} onClick={togglePlay} aria-label={isPlaying ? 'Pause preview' : 'Play preview'}>
            {isPlaying ? <Pause weight="fill" /> : <Play weight="fill" />}
          </button>

          <button type="button" className={styles.search} onClick={() => onSearch(beatmap)} title="Search similar">
            <span className={styles.title}>{displayTitle(beatmap)}</span>
            <MagnifyingGlass />
          </button>

          <div className={styles.volume}>
            <button type="button" className={styles.control} onClick={() => setMuted(!muted)} aria-label={muted ? 'Unmute preview' : 'Mute preview'}>
              <VolumeIcon />
            </button>
            <input
              type="range"
              min="0"
              max="1"
              step="0.01"
              value={audibleVolume}
              style={progressStyle(audibleVolume)}
              onChange={(event) => changeVolume(Number(event.target.value))}
              aria-label="Preview volume"
            />
          </div>

          <input
            ref={progressRef}
            className={styles.progress}
            type="range"
            min="0"
            max={duration}
            step="0.1"
            defaultValue="0"
            style={progressStyle(0)}
            disabled={!duration}
            onInput={(event) => {
              const { value, style } = event.currentTarget
              style.setProperty('--range-progress', `${Number(value) / duration * 100}%`)
              audioRef.current!.currentTime = Number(value)
            }}
            aria-label="Preview progress"
          />
        </aside>
      ) : null}
    </>
  )

  return { player, playPreview, playingSetId: isPlaying ? beatmap!.beatmapset_id : null }
}
