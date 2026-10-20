import { Outlet } from "react-router-dom"
import { motion } from "framer-motion"
import { useLocation } from "react-router-dom"
import { Sidebar } from "./Sidebar"
import { TopBar } from "./TopBar"
import { LandingHeader } from "./LandingHeader"

export function AppShell() {
  const location = useLocation()
  const isLandingPage = location.pathname === "/" || location.pathname === "/dashboard"

  if (isLandingPage) {
    return (
      <div className="min-h-screen w-full bg-background text-foreground flex flex-col">
        <LandingHeader />
        <main className="flex-1 w-full">
          <Outlet />
        </main>
      </div>
    )
  }

  return (
    <div className="flex h-screen w-full bg-background text-foreground overflow-hidden">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <TopBar />
        <main className="flex-1 overflow-y-auto">
          <motion.div
            key={location.pathname}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18, ease: "easeOut" }}
            className="min-h-full p-6 md:p-8 max-w-[1240px] mx-auto w-full flex flex-col"
          >
            <Outlet />
          </motion.div>
        </main>
      </div>
    </div>
  )
}
