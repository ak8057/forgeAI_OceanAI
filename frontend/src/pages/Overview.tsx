import { ArrowRight, Boxes, CircleDot, Plus, Radio } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getHealth } from '../lib/api'
import type { AxiosError } from 'axios'
import { Button } from '@/components/ui/button'

type ConnectionState = 'checking' | 'connected' | 'unavailable'

export function Overview() {
  const [connection, setConnection] = useState<ConnectionState>('checking')

  useEffect(() => {
    let active = true
    getHealth()
      .then(() => active && setConnection('connected'))
      .catch((_error: AxiosError) => active && setConnection('unavailable'))
    return () => { active = false }
  }, [])

  const connectionText = {
    checking: 'Checking API',
    connected: 'API connected',
    unavailable: 'API unavailable',
  }[connection]

  return (
    <div className="page-enter">
      <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> YOUR AGENT WORKSPACE</div>
          <h1 className="page-title mt-3">Build something <span className="title-gradient">intelligent.</span></h1>
          <p className="mt-2 max-w-xl text-sm leading-6 text-zinc-500">Design, evaluate, and refine AI agents in one focused workspace.</p>
        </div>
        <Button asChild className="self-start sm:self-auto">
          <Link to="/new-build"><Plus size={16} />New build</Link>
        </Button>
      </div>

      <section className="welcome-panel mt-9">
        <div className="welcome-grid" />
        <div className="welcome-content">
          <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-violet/20 bg-violet/[0.08] px-3 py-1.5 text-[11px] font-medium text-violet-200">
            <span className="status-pulse" /> FACTORY STATUS <span className="text-violet-300/50">/</span> READY
          </div>
          <h2 className="max-w-2xl text-2xl font-medium leading-tight tracking-[-0.04em] text-white sm:text-[30px]">Your next agent starts with an idea.</h2>
          <p className="mt-3 max-w-lg text-sm leading-6 text-zinc-400">Bring a task, a workflow, or a problem worth solving. ForgeAI gives you the space to shape it into an agent.</p>
          <Link to="/new-build" className="text-link mt-6">Start your first build <ArrowRight size={14} /></Link>
        </div>
        <div className="welcome-orbit" aria-hidden="true">
          <div className="orbit-ring orbit-ring-outer" />
          <div className="orbit-ring orbit-ring-inner" />
          <div className="orbit-core"><Boxes size={23} strokeWidth={1.5} /></div>
          <span className="orbit-node orbit-node-a"><CircleDot size={13} /></span>
          <span className="orbit-node orbit-node-b"><Radio size={12} /></span>
        </div>
      </section>

      <div className="mt-8 grid gap-4 lg:grid-cols-[1.4fr_1fr]">
        <section className="surface-card min-h-[230px]">
          <div className="flex items-center justify-between border-b border-line px-5 py-4">
            <div><h3 className="text-sm font-medium text-zinc-200">Recent builds</h3><p className="mt-1 text-xs text-zinc-600">Your agent projects</p></div>
            <span className="subtle-count">0</span>
          </div>
          <div className="flex min-h-[155px] flex-col items-center justify-center px-6 text-center">
            <div className="small-empty-icon"><Boxes size={17} /></div>
            <p className="mt-3 text-xs font-medium text-zinc-400">No builds yet</p>
            <p className="mt-1 text-xs text-zinc-600">Your projects will appear here.</p>
          </div>
        </section>
        <section className="surface-card min-h-[230px]">
          <div className="border-b border-line px-5 py-4">
            <h3 className="text-sm font-medium text-zinc-200">System connection</h3>
            <p className="mt-1 text-xs text-zinc-600">Live service status</p>
          </div>
          <div className="space-y-4 p-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5 text-xs text-zinc-400"><span className={`connection-indicator connection-${connection}`} />ForgeAI API</div>
              <span className={`connection-label connection-label-${connection}`}>{connectionText}</span>
            </div>
            <p className="border-t border-line pt-4 text-xs leading-5 text-zinc-600">
              {connection === 'unavailable' ? 'Start the backend to enable workspace connectivity.' : 'Connection status is checked against the live health endpoint.'}
            </p>
          </div>
        </section>
      </div>
    </div>
  )
}
