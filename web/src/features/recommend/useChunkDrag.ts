import { useState } from 'react'
import type { PointerEvent } from 'react'
import type { Range } from './rangeFilters'

type Drag = {
  start: number
  end: number
}

function chunkAt({ currentTarget, clientX }: PointerEvent<HTMLElement>) {
  const following = [...currentTarget.children].findIndex((chunk) => clientX < chunk.getBoundingClientRect().right)
  return following === -1 ? currentTarget.children.length - 1 : following
}

export function useChunkDrag(chunks: readonly Range[], onSelect: (range: Range) => void) {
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
