import { useState } from 'react'
import { Select } from '@base-ui/react/select'
import { InlineFilter } from './InlineFilter'
import type { RecommendSearch } from './filters'
import styles from './RecommendForm.module.css'

type DateRange = Pick<RecommendSearch, 'minDate' | 'maxDate'>

type DateFilterProps = DateRange & {
  onValueCommit: (range: DateRange) => void
}

const monthNames = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
const months = monthNames.map((label, index) => ({ value: String(index + 1).padStart(2, '0'), label }))
const firstYear = 2007
const earliestTimeZoneOffset = 14 * 60 * 60 * 1000
const lastYear = new Date(Date.now() + earliestTimeZoneOffset).getUTCFullYear()
const years = Array.from({ length: lastYear - firstYear + 1 }, (_, index) => {
  const year = String(firstYear + index)
  return { value: year, label: year }
})
const earliest = `${firstYear}-01`
const latest = `${lastYear}-12`

function formatMonth(date: string) {
  const [year, month] = date.split('-')
  return `${monthNames[Number(month) - 1]} ${year}`
}

function formatRange(min: string, max: string) {
  const wholeYears = min.endsWith('-01') && max.endsWith('-12')
  const from = wholeYears ? min.slice(0, 4) : formatMonth(min)
  const to = wholeYears ? max.slice(0, 4) : formatMonth(max)
  if (from === to) {
    return [from]
  }
  if (min === earliest) {
    return [`≤${to}`]
  }
  if (max === latest) {
    return [`≥${from}`]
  }
  return [from, to]
}

export function DateFilter({ minDate, maxDate, onValueCommit }: DateFilterProps) {
  const [open, setOpen] = useState(false)
  const min = minDate ?? earliest
  const max = maxDate ?? latest

  function commit(nextMin: string, nextMax: string) {
    onValueCommit({
      minDate: nextMin === earliest ? undefined : nextMin,
      maxDate: nextMax === latest ? undefined : nextMax,
    })
  }

  return (
    <InlineFilter
      label="Date"
      name="date"
      value={minDate || maxDate ? formatRange(min, max) : null}
      open={open}
      onOpenChange={setOpen}
      onClear={() => commit(earliest, latest)}
    >
      <span className={styles['date-range']}>
        from
        <MonthPicker label="From" value={min} active={minDate !== undefined} onChange={(date) => commit(date, date > max ? date : max)} />
        to
        <MonthPicker label="To" value={max} active={maxDate !== undefined} onChange={(date) => commit(date < min ? date : min, date)} />
      </span>
    </InlineFilter>
  )
}

type MonthPickerProps = {
  label: string
  value: string
  active: boolean
  onChange: (date: string) => void
}

function MonthPicker({ label, value, active, onChange }: MonthPickerProps) {
  const [year, month] = value.split('-')

  return (
    <span className={styles['month-picker']} data-active={active || undefined}>
      <OptionGrid label={`${label} month`} value={month} options={months} onChange={(next) => onChange(`${year}-${next}`)} />
      <OptionGrid label={`${label} year`} value={year} options={years} onChange={(next) => onChange(`${next}-${month}`)} />
    </span>
  )
}

type Option = {
  value: string
  label: string
}

type OptionGridProps = {
  label: string
  value: string
  options: readonly Option[]
  onChange: (value: string) => void
}

function OptionGrid({ label, value, options, onChange }: OptionGridProps) {
  return (
    <Select.Root items={options} value={value} modal={false} onValueChange={(next) => next !== null && onChange(next)}>
      <Select.Trigger className={styles['date-trigger']} aria-label={label}>
        <Select.Value />
      </Select.Trigger>
      <Select.Portal>
        <Select.Positioner className={styles['date-positioner']} align="start" alignOffset={-12} sideOffset={2} alignItemWithTrigger={false}>
          <Select.Popup className={styles['date-popup']}>
            <Select.List className={styles['date-grid']}>
              {options.map((option) => (
                <Select.Item key={option.value} className={styles['date-option']} value={option.value}>
                  <Select.ItemText>{option.label}</Select.ItemText>
                </Select.Item>
              ))}
            </Select.List>
          </Select.Popup>
        </Select.Positioner>
      </Select.Portal>
    </Select.Root>
  )
}
