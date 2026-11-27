import { Slot } from '@radix-ui/react-slot'
import { cva, type VariantProps } from 'class-variance-authority'
import { forwardRef, type ButtonHTMLAttributes } from 'react'
import { cn } from '@/lib/utils'

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-violet disabled:pointer-events-none disabled:opacity-50',
  {
    variants: {
      variant: {
        default: 'border border-violet/40 bg-violet text-white shadow-[0_4px_18px_rgba(105,76,224,0.17)] hover:brightness-110',
        secondary: 'border border-line bg-panel text-zinc-200 hover:bg-white/[0.06]',
        outline: 'border border-line bg-transparent text-zinc-300 hover:bg-white/[0.04]',
        ghost: 'border border-transparent bg-transparent text-zinc-400 hover:bg-white/[0.05] hover:text-zinc-100',
      },
      size: {
        default: 'h-9 px-3.5',
        sm: 'h-8 px-3',
        icon: 'h-8 w-8',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'default',
    },
  },
)

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  asChild?: boolean
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ asChild = false, className, size, variant, ...props }, ref) => {
    const Component = asChild ? Slot : 'button'

    return <Component ref={ref} className={cn(buttonVariants({ size, variant }), className)} {...props} />
  },
)

Button.displayName = 'Button'
