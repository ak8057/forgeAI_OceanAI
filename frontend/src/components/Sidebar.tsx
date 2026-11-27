import {
  Activity,
  Blocks,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  GitBranch,
  History,
  LayoutDashboard,
  MessageSquareText,
  Plus,
} from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { Brand } from './Brand'
import { cn } from '../lib/utils'

const navigation = [
  { label: 'Overview', path: '/', icon: LayoutDashboard },
  { label: 'New Build', path: '/new-build', icon: Plus },
  { label: 'Factory Floor', path: '/factory-floor', icon: Activity },
  { label: 'Agent Blueprint', path: '/agent-blueprint', icon: GitBranch },
  { label: 'Evaluation Lab', path: '/evaluation-lab', icon: FlaskConical },
  { label: 'Optimization History', path: '/optimization-history', icon: History },
  { label: 'Playground', path: '/playground', icon: MessageSquareText },
]

interface SidebarProps {
  collapsed: boolean
  mobileOpen: boolean
  onToggle: () => void
  onNavigate: () => void
}

export function Sidebar({ collapsed, mobileOpen, onToggle, onNavigate }: SidebarProps) {
  return (
    <>
      {mobileOpen && <button className="mobile-backdrop lg:hidden" aria-label="Close navigation" onClick={onNavigate} />}
      <aside className={cn('sidebar', collapsed && 'sidebar-collapsed', mobileOpen && 'sidebar-mobile-open')}>
        <div className="flex h-[76px] items-center justify-between border-b border-line px-5">
          <Brand compact={collapsed} />
          <button className="icon-button hidden lg:grid" onClick={onToggle} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
            {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </button>
        </div>
        <div className="px-3 pt-7">
          {!collapsed && <div className="nav-section-label">Workspace</div>}
          <nav className="mt-3 space-y-1">
            {navigation.map(({ label, path, icon: Icon }) => (
              <NavLink
                key={path}
                to={path}
                end={path === '/'}
                title={collapsed ? label : undefined}
                onClick={onNavigate}
                className={({ isActive }) => cn('nav-link', isActive && 'nav-link-active', collapsed && 'nav-link-collapsed')}
              >
                <Icon size={17} strokeWidth={1.8} />
                {!collapsed && <span>{label}</span>}
              </NavLink>
            ))}
          </nav>
        </div>
        {!collapsed && (
          <div className="mt-auto p-4">
            <div className="rounded-xl border border-line bg-white/[0.025] p-3.5">
              <div className="flex items-center gap-2 text-xs font-medium text-zinc-300">
                <Blocks size={14} className="text-violet" />
                Your factory
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-zinc-500">Your workspace is ready for its first build.</p>
            </div>
            <div className="mt-5 border-t border-line pt-4 text-[10px] tracking-wide text-zinc-600">FORGEAI <span className="text-zinc-500">·</span> v0.1.0</div>
          </div>
        )}
      </aside>
    </>
  )
}
