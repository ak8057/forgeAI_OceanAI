import { Bell, Command, Menu, Search } from 'lucide-react'
import { Brand } from './Brand'
import { useLocation } from 'react-router-dom'

interface TopbarProps {
  onOpenMobileNav: () => void
}

export function Topbar({ onOpenMobileNav }: TopbarProps) {
  const { pathname } = useLocation()
  const currentPage = {
    '/': 'Overview',
    '/new-build': 'New Build',
    '/factory-floor': 'Factory Floor',
    '/agent-blueprint': 'Agent Blueprint',
    '/evaluation-lab': 'Evaluation Lab',
    '/optimization-history': 'Optimization History',
    '/playground': 'Playground',
  }[pathname] ?? 'Workspace'

  return (
    <header className="topbar">
      <div className="flex min-w-0 items-center gap-3">
        <button className="icon-button lg:hidden" onClick={onOpenMobileNav} aria-label="Open navigation">
          <Menu size={18} />
        </button>
        <div className="lg:hidden"><Brand compact /></div>
        <div className="hidden items-center gap-2 text-xs text-zinc-500 lg:flex">
          <span>Workspace</span><span className="text-zinc-700">/</span><span className="text-zinc-300">{currentPage}</span>
        </div>
      </div>
      <div className="flex items-center gap-2 sm:gap-3">
        <button className="search-trigger" aria-label="Search">
          <Search size={15} /><span className="hidden sm:inline">Search anything</span><kbd className="hidden md:inline-flex"><Command size={10} /> K</kbd>
        </button>
        <div className="topbar-divider hidden sm:block" />
        <button className="icon-button relative" aria-label="Notifications"><Bell size={17} /><span className="notification-dot" /></button>
        <div className="topbar-divider" />
        <button className="avatar" aria-label="Account menu">F</button>
      </div>
    </header>
  )
}
