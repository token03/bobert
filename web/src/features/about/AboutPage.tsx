import { Link } from '@tanstack/react-router'
import { repositoryUrl, userUrl } from '../../shared/urls'
import { defaultSearch } from '../recommend/filters'
import styles from './AboutPage.module.css'

export function AboutPage() {
  return (
    <main className={styles['page']}>
      <nav className={styles['nav']}>
        <Link to="/recommendations" search={defaultSearch}>back</Link>
        <span>
          made by <a href={userUrl(4881051)} target="_blank" rel="noreferrer">tkn</a>
          {' · '}<a href={repositoryUrl} target="_blank" rel="noreferrer">github</a>
        </span>
      </nav>

      <h2>why the name bobert?</h2>
      <p>(b)idirectional (o)su! (b)eatmap (e)ncoder (r)epresentations (f)rom (t)ransformers</p>
    </main>
  )
}
