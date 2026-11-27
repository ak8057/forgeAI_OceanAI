import { Box } from 'lucide-react'

interface BrandProps {
  compact?: boolean
}

export function Brand({ compact = false }: BrandProps) {
  return (
    <div className="flex items-center gap-3">
      <div className="brand-mark">
        <Box size={19} strokeWidth={2.2} />
      </div>
      {!compact && (
        <div className="min-w-0">
          <div className="text-[15px] font-semibold tracking-[-0.04em] text-white">ForgeAI</div>
          <div className="mt-0.5 text-[10px] font-medium uppercase tracking-[0.16em] text-zinc-500">Agent factory</div>
        </div>
      )}
    </div>
  )
}
