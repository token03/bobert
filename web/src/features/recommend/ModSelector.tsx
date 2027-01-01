import type { ModCombo } from '../../shared/types'
import { conflictingMod, mods } from './filters'
import type { Mod } from './filters'
import styles from './RecommendForm.module.css'

type ModSelectorProps = {
  value: ModCombo
  onValueChange: (value: ModCombo) => void
}

const buttonOrder: readonly Mod[] = ['hd', 'dt', 'hr', 'ez', 'ht', 'fl']

export function ModSelector({ value, onValueChange }: ModSelectorProps) {
  function toggle(toggled: Mod) {
    const combo = mods.filter((mod) => mod === toggled
      ? !value.includes(mod)
      : value.includes(mod) && mod !== conflictingMod[toggled])
    onValueChange((combo.join('') || 'nm') as ModCombo)
  }

  return (
    <div className={styles['mod-controls']} role="group" aria-label="Mods">
      <button type="button" aria-pressed={value === 'nm'} onClick={() => onValueChange('nm')}>nm</button>
      {buttonOrder.map((mod) => (
        <button key={mod} type="button" aria-pressed={value.includes(mod)} onClick={() => toggle(mod)}>{mod}</button>
      ))}
    </div>
  )
}
