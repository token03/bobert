import { useState } from 'react'
import { InlineFilter } from './InlineFilter'
import { statuses } from './filters'
import type { RecommendSearch } from './filters'
import styles from './RecommendForm.module.css'

type StatusFilterProps = {
  value: RecommendSearch['status']
  onValueCommit: (value: RecommendSearch['status']) => void
}

export function StatusFilter({ value = [], onValueCommit }: StatusFilterProps) {
  const [open, setOpen] = useState(false)

  function toggle(status: (typeof statuses)[number]) {
    const next = statuses.filter((option) => value.includes(option) !== (option === status))
    onValueCommit(next.length ? next : undefined)
  }

  return (
    <InlineFilter
      label="Status"
      name="status"
      value={value.length ? [value.join(', ')] : null}
      open={open}
      onOpenChange={setOpen}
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
