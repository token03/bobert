import { useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { X } from '@phosphor-icons/react'
import styles from './RecommendForm.module.css'

type InlineFilterProps = {
  label: string
  name: string
  value: readonly string[] | null
  open: boolean
  onOpenChange: (open: boolean) => void
  onClear: () => void
  children: ReactNode
}

export function InlineFilter({ label, name, value, open, onOpenChange, onClear, children }: InlineFilterProps) {
  const filterRef = useRef<HTMLSpanElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const pressedOutsideRef = useRef<Node | null>(null)

  useEffect(() => {
    if (!open) {
      return
    }
    pressedOutsideRef.current = null
    filterRef.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' })

    function markPressOutside(event: PointerEvent) {
      pressedOutsideRef.current = event.target as Node
    }
    function closeIfPressedNodeWasReplaced() {
      if (pressedOutsideRef.current?.isConnected === false) {
        onOpenChange(false)
      }
    }
    function closeOnOutsideClick() {
      if (pressedOutsideRef.current) {
        onOpenChange(false)
      }
    }
    document.addEventListener('pointerdown', markPressOutside, true)
    document.addEventListener('pointerup', closeIfPressedNodeWasReplaced, true)
    document.addEventListener('click', closeOnOutsideClick, true)
    return () => {
      document.removeEventListener('pointerdown', markPressOutside, true)
      document.removeEventListener('pointerup', closeIfPressedNodeWasReplaced, true)
      document.removeEventListener('click', closeOnOutsideClick, true)
    }
  }, [open, onOpenChange])

  return (
    <span
      ref={filterRef}
      className={styles['filter']}
      data-open={open || undefined}
      onPointerDownCapture={() => {
        pressedOutsideRef.current = null
      }}
      onKeyDown={(event) => {
        if (open && event.key === 'Escape' && event.currentTarget.contains(event.target as Node)) {
          onOpenChange(false)
          triggerRef.current?.focus()
        }
      }}
    >
      <button
        ref={triggerRef}
        className={styles['filter-trigger']}
        type="button"
        data-active={value !== null || undefined}
        aria-expanded={open}
        aria-label={`${label}: ${value?.join('–') ?? 'Any'}`}
        onClick={() => onOpenChange(!open)}
      >
        <span className={styles['filter-name']}>{name}</span>
        {value !== null && !open ? (
          <span className={styles['filter-value']}>{value.map((part, index) => <span key={index}>{part}</span>)}</span>
        ) : null}
      </button>
      {open ? children : null}
      {value !== null && !open ? (
        <button className={styles['filter-clear']} type="button" onClick={onClear} aria-label={`Clear ${label} filter`}>
          <X />
        </button>
      ) : null}
    </span>
  )
}
