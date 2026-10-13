import React from "react"
import { AppBreadcrumbs } from "./AppBreadcrumbs"

interface PageHeaderProps {
  category?: string
  title: string
  description?: string
  actions?: React.ReactNode
  breadcrumbs?: { label: string; href?: string }[]
}

export function PageHeader({ category, title, description, actions, breadcrumbs }: PageHeaderProps) {
  return (
    <div className="flex flex-col gap-4 md:flex-row md:items-start md:justify-between mb-8">
      <div className="space-y-1.5 flex-1">
        {breadcrumbs && breadcrumbs.length > 0 && (
          <div className="mb-4">
            <AppBreadcrumbs items={breadcrumbs} />
          </div>
        )}
        
        {category && (
          <p className="text-xs font-semibold uppercase tracking-wider text-ai">{category}</p>
        )}
        <h1 className="text-3xl font-extrabold tracking-tight lg:text-4xl">{title}</h1>
        {description && (
          <p className="text-lg text-muted-foreground mt-1 max-w-3xl">{description}</p>
        )}
      </div>
      {actions && (
        <div className="flex items-center gap-2 mt-4 md:mt-0 shrink-0">
          {actions}
        </div>
      )}
    </div>
  )
}
