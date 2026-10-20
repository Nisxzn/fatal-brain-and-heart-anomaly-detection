import { useState } from "react"
import { Link, useLocation } from "react-router-dom"
import { 
  Plus, 
  BookOpen,
  Info,
  Settings,
  ChevronLeft,
  ChevronRight,
  Activity
} from "lucide-react"
import { cn } from "@/lib/utils"

export const navigation = [
  { name: "New Analysis", href: "/analysis", icon: Plus },
  { name: "Learn", href: "/guide", icon: BookOpen },
  { name: "About", href: "/about", icon: Info },
  { name: "Settings", href: "/settings", icon: Settings },
]

export function Sidebar() {
  const [collapsed, setCollapsed] = useState(false)
  const location = useLocation()

  return (
    <aside
      className={cn(
        "hidden md:flex flex-col border-r border-border bg-sidebar transition-all duration-200 z-30 shrink-0",
        collapsed ? "w-[56px]" : "w-[220px]"
      )}
    >
      {/* Brand */}
      <Link
        to="/"
        className={cn(
          "flex h-16 items-center border-b border-border shrink-0 hover:bg-secondary/40 transition-colors",
          collapsed ? "justify-center px-0" : "px-4 gap-2.5"
        )}
        title="FetalSense AI Home"
      >
        <div className="w-7 h-7 rounded-lg bg-foreground text-background flex items-center justify-center shrink-0 shadow-xs">
          <Activity className="w-4 h-4 stroke-[2]" />
        </div>
        {!collapsed && (
          <span className="font-semibold text-sm tracking-tight text-foreground whitespace-nowrap">
            FetalSense AI
          </span>
        )}
      </Link>

      {/* Navigation */}
      <div className="flex-1 overflow-y-auto py-3">
        <nav className={cn("flex flex-col gap-0.5", collapsed ? "px-2" : "px-3")}>
          {navigation.map((item) => {
            const isActive = location.pathname === item.href ||
              (location.pathname.startsWith(item.href) && item.href !== "/dashboard" && item.href !== "/")
            return (
              <Link
                key={item.name}
                to={item.href}
                className={cn(
                  "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-sm font-medium transition-colors duration-150",
                  isActive
                    ? "bg-secondary text-foreground font-semibold"
                    : "text-muted-foreground hover:text-foreground hover:bg-secondary/60",
                  collapsed && "justify-center px-0 w-9 h-9"
                )}
                title={collapsed ? item.name : undefined}
              >
                <item.icon className="h-4 w-4 shrink-0" strokeWidth={isActive ? 2 : 1.5} />
                {!collapsed && <span>{item.name}</span>}
              </Link>
            )
          })}
        </nav>
      </div>

      {/* Collapse toggle */}
      <div className={cn(
        "h-16 border-t border-border flex items-center shrink-0",
        collapsed ? "justify-center" : "justify-end px-3"
      )}>
        <button
          onClick={() => setCollapsed(!collapsed)}
          className="w-8 h-8 flex items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors cursor-pointer"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
        </button>
      </div>
    </aside>
  )
}
