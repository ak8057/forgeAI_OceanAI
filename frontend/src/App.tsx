import { useState } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import { EmptyState } from './components/EmptyState'
import { Sidebar } from './components/Sidebar'
import { Topbar } from './components/Topbar'
import { Overview } from './pages/Overview'

const pages = [
  { path: '/new-build', title: 'New Build', description: 'Start a new agent project when you are ready to define its purpose and workflow.' },
  { path: '/factory-floor', title: 'Factory Floor', description: 'Build activity and agent runs will be available here when the factory is connected.' },
  { path: '/agent-blueprint', title: 'Agent Blueprint', description: 'Your agent designs and workflow blueprints will live here.' },
  { path: '/evaluation-lab', title: 'Evaluation Lab', description: 'Evaluation tools and results will appear here once configured.' },
  { path: '/optimization-history', title: 'Optimization History', description: 'Optimization runs will be recorded here after they are available.' },
  { path: '/playground', title: 'Playground', description: 'A space to interact with your agents will be available here.' },
]

function App() {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()

  return (
    <div className="app-shell">
      <Sidebar
        collapsed={collapsed}
        mobileOpen={mobileOpen}
        onToggle={() => setCollapsed((value) => !value)}
        onNavigate={() => setMobileOpen(false)}
      />
      <div className={`app-main ${collapsed ? 'app-main-expanded' : ''}`}>
        <Topbar onOpenMobileNav={() => setMobileOpen(true)} />
        <main className="main-content" key={location.pathname}>
          <Routes>
            <Route path="/" element={<Overview />} />
            {pages.map((page) => (
              <Route
                key={page.path}
                path={page.path}
                element={<div className="page-enter"><div className="eyebrow"><span className="eyebrow-line" /> WORKSPACE</div><h1 className="page-title mt-3">{page.title}</h1><div className="mt-8"><EmptyState title="Nothing here yet" description={page.description} actionLabel={page.path === '/new-build' ? undefined : 'Create a build'} /></div></div>}
              />
            ))}
            <Route path="*" element={<EmptyState title="Page not found" description="This workspace route does not exist." actionLabel="Back to overview" actionTo="/" />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}

export default App
