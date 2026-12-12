import { useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { Moon, Sun, Menu, X, ChevronDown } from 'lucide-react'
import { useApp } from '../contexts/AppContext'

const items = [
  ['/', 'dashboard'], ['/detection', 'detection'], ['/federated', 'federated'], ['/monitoring', 'monitoring'], ['/experiments', 'experiments'], ['/about', 'about'],
] as const
const manageItems = [['/architecture','cnnArchitecture'],['/clients','clients'],['/datasets','datasets'],['/runs','runs'],['/models','models']] as const

export default function Navbar() {
  const { theme, setTheme, language, setLanguage, t } = useApp()
  const [open, setOpen] = useState(false)
  const [manageOpen, setManageOpen] = useState(false)
  return <header className="navbar">
    <Link className="brand" to="/" aria-label="AntiPneumo home"><img src="/logo.png" alt="Logo AntiPneumo"/><span>AntiPneumo</span></Link>
    <button className="nav-toggle" aria-label="Menu" onClick={() => setOpen(v => !v)}>{open ? <X/> : <Menu/>}</button>
    <nav className={open ? 'nav-links open' : 'nav-links'}>
      {items.map(([path, key]) => <NavLink key={path} to={path} onClick={() => setOpen(false)}>{t(key as never)}</NavLink>)}
      <div className="manage-menu">
        <button className="manage-trigger" aria-expanded={manageOpen} onClick={() => setManageOpen(value => !value)}>{t('management')}<ChevronDown size={15}/></button>
        {manageOpen&&<div className="manage-dropdown">{manageItems.map(([path,key])=><NavLink key={path} to={path} onClick={()=>{setManageOpen(false);setOpen(false)}}>{t(key as never)}</NavLink>)}</div>}
      </div>
    </nav>
    <div className="nav-actions">
      <button className="icon-button" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} aria-label="Theme">{theme === 'light' ? <Moon/> : <Sun/>}</button>
      <button className="language-button" onClick={() => setLanguage(language === 'fr' ? 'en' : 'fr')} aria-label="Language">{language.toUpperCase()}</button>
    </div>
  </header>
}
