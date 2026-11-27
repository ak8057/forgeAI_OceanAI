import type { LucideIcon } from 'lucide-react'
import { ArrowUpRight, Sparkles } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Button } from '@/components/ui/button'

interface EmptyStateProps {
  icon?: LucideIcon
  title: string
  description: string
  actionLabel?: string
  actionTo?: string
}

export function EmptyState({ icon: Icon = Sparkles, title, description, actionLabel, actionTo = '/new-build' }: EmptyStateProps) {
  return (
    <div className="empty-state">
      <div className="empty-icon"><Icon size={21} strokeWidth={1.6} /></div>
      <h2 className="mt-5 text-base font-medium tracking-tight text-zinc-100">{title}</h2>
      <p className="mt-2 max-w-sm text-sm leading-6 text-zinc-500">{description}</p>
      {actionLabel && (
        <Button asChild className="mt-6">
          <Link to={actionTo}>{actionLabel}<ArrowUpRight size={14} /></Link>
        </Button>
      )}
    </div>
  )
}
