import type { ModCombo } from '../../shared/types'
import { conflictingMod, modCombos, mods } from './filters'
import type { Mod } from './filters'
import styles from './RecommendForm.module.css'

type ModSelectorProps = {
  value: ModCombo | undefined
  onValueChange: (value: ModCombo | undefined) => void
}

const buttonOrder: readonly Mod[] = ['hd', 'dt', 'hr', 'ez', 'ht', 'fl']

export function ModSelector({ value, onValueChange }: ModSelectorProps) {
  function toggle(toggled: Mod) {
    const combo = mods.filter((mod) => mod === toggled
      ? !value?.includes(mod)
      : value?.includes(mod) && mod !== conflictingMod[toggled])
    onValueChange(modCombos.find((option) => option === (combo.join('') || 'nm')))
  }

  return (
    <div className={styles['mod-controls']} role="group" aria-label="Mods">
      <button type="button" aria-pressed={value === undefined} aria-label="match %" title="match %" onClick={() => onValueChange(undefined)}>%</button>
      <button type="button" aria-pressed={value === 'nm'} onClick={() => onValueChange('nm')}>nm</button>
      {buttonOrder.map((mod) => (
        <button key={mod} type="button" aria-pressed={Boolean(value?.includes(mod))} onClick={() => toggle(mod)}>{mod}</button>
      ))}
    </div>
  )
}
