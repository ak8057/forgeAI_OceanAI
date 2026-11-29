import { useState } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import { EmptyState } from './components/EmptyState'
import { Sidebar } from './components/Sidebar'
import { Topbar } from './components/Topbar'
import { Overview } from './pages/Overview'
import { NewBuild } from './pages/NewBuild'
import { EvaluationLab } from './pages/EvaluationLab'
import { OptimizationHistory } from './pages/OptimizationHistory'
import { Playground } from './pages/Playground'

const pages = [
  { path: '/factory-floor', title: 'Factory Floor', description: 'Build activity and agent runs will be available here when the factory is connected.' },
  { path: '/agent-blueprint', title: 'Agent Blueprint', description: 'Your agent designs and workflow blueprints will live here.' },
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
            <Route path="/new-build" element={<NewBuild />} />
            <Route path="/evaluation-lab" element={<EvaluationLab />} />
            <Route path="/optimization-history" element={<OptimizationHistory />} />
            <Route path="/playground" element={<Playground />} />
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
