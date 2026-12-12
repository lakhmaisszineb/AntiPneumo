import type { ReactNode } from 'react'
import Navbar from './Navbar'

export default function Layout({ children }: { children: ReactNode }) {
  return <><Navbar/><main className="page-shell">{children}</main><footer><span>AntiPneumo</span><small>Experimental educational and research prototype</small></footer></>
}
