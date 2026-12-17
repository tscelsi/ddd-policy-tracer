import { AskSidebar } from "@/components/ask/AskSidebar";
import { Masthead } from "@/components/Masthead";

/** Frame browse routes with the shared masthead, Ask panel, and colophon. */
export default function DashboardLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <div className="dashboard min-h-screen">
      <Masthead />
      <main className="@container mx-auto min-h-[calc(100vh-260px)] w-[min(100%-2rem,1180px)] pb-12">
        {children}
      </main>
      <AskSidebar />
      <footer className="label-caps mx-auto w-[min(100%-2rem,1180px)] border-t border-rule py-4">
        Local views of the Hansard speeches saved in SQLite
      </footer>
    </div>
  );
}
