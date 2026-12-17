import Link from "next/link";
import "./dashboard.css";
import { AskSidebar } from "@/components/ask/AskSidebar";

/** Frame browse routes with the shared Hansard navigation and footer. */
export default function DashboardLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div className="dashboard-header-inner">
          <Link className="dashboard-brand" href="/">
            HANSARD INSIGHTS
          </Link>
          <nav aria-label="Main navigation" className="dashboard-nav">
            <Link href="/speeches">Speeches</Link>
            <Link href="/members">Members</Link>
            <Link href="/bills/summary">Bills</Link>
            <Link href="/ask">Ask</Link>
          </nav>
        </div>
      </header>
      <main className="dashboard-main">{children}</main>
      <AskSidebar />
      <footer className="dashboard-footer">
        Local views of the Hansard speeches saved in SQLite
      </footer>
    </div>
  );
}
