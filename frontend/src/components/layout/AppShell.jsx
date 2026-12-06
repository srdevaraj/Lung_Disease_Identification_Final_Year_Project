import { useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  ChevronDown,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  ScanLine,
  UserCircle,
  X,
} from "lucide-react";
import BrandLogo, { BRAND_NAME } from "../common/BrandLogo";
import { useAuth } from "../../hooks/useAuth";
import "./AppShell.css";

const PAGE_META = [
  { match: "/dashboard", title: "Dashboard", breadcrumb: "Workspace" },
  { match: "/analyze", title: "Chest X-Ray Analysis", breadcrumb: "Workspace" },
  { match: "/history", title: "Analysis History", breadcrumb: "Workspace" },
  { match: "/analyses/", title: "Analysis & Report Details", breadcrumb: "Analysis History" },
  { match: "/profile", title: "User Profile", breadcrumb: "Account" },
];

function getInitials(fullName) {
  if (!fullName) return "U";
  const parts = fullName.trim().split(/\s+/);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export default function AppShell() {
  const { user, logout } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef(null);

  const pageMeta =
    PAGE_META.find((item) => location.pathname.startsWith(item.match)) || PAGE_META[0];

  useEffect(() => {
    setSidebarOpen(false);
    setMenuOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    document.title = `${pageMeta.title} — ${BRAND_NAME}`;
  }, [pageMeta.title]);

  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === "Escape") {
        setSidebarOpen(false);
        setMenuOpen(false);
      }
    }
    function handleClickOutside(e) {
      if (menuRef.current && !menuRef.current.contains(e.target)) {
        setMenuOpen(false);
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handleClickOutside);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handleClickOutside);
    };
  }, []);

  function handleLogout() {
    logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className="shell">
      <div
        className={`sidebar-backdrop ${sidebarOpen ? "open" : ""}`}
        onClick={() => setSidebarOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`} aria-label="Primary navigation">
        <div className="sidebar-brand">
          <BrandLogo size="md" theme="dark" />
          <button
            type="button"
            className="sidebar-close-btn"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="sidebar-nav">
          <div className="sidebar-section-label">Workspace</div>
          <NavLink
            to="/dashboard"
            className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
          >
            <LayoutDashboard size={17} />
            <span>Dashboard</span>
          </NavLink>
          <NavLink
            to="/analyze"
            className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
          >
            <ScanLine size={17} />
            <span>New X-ray Analysis</span>
          </NavLink>
          <NavLink
            to="/history"
            className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
          >
            <History size={17} />
            <span>Analysis History</span>
          </NavLink>
          <NavLink
            to="/profile"
            className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
          >
            <UserCircle size={17} />
            <span>Profile</span>
          </NavLink>
        </nav>

        <div className="sidebar-footer">
          <button type="button" className="sidebar-logout-btn" onClick={handleLogout}>
            <LogOut size={16} />
            <span>Logout</span>
          </button>
          <p className="sidebar-note">
            Research &amp; decision-support only. Not a standalone diagnostic device.
          </p>
        </div>
      </aside>

      <div className="shell-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={sidebarOpen}
            >
              <Menu size={18} />
            </button>
            <div className="mobile-topbar-brand">
              <BrandLogo size="sm" theme="light" showTagline={false} markOnly />
            </div>
            <div style={{ minWidth: 0 }}>
              <div className="topbar-breadcrumb">
                <span>{pageMeta.breadcrumb}</span>
                <span aria-hidden="true">/</span>
                <span>{pageMeta.title}</span>
              </div>
              <h1 className="topbar-title">{pageMeta.title}</h1>
            </div>
          </div>

          <div className="profile-menu-wrapper" ref={menuRef}>
            <button
              type="button"
              className="profile-trigger"
              onClick={() => setMenuOpen((prev) => !prev)}
              aria-haspopup="menu"
              aria-expanded={menuOpen}
            >
              <span className="avatar-circle" aria-hidden="true">
                {getInitials(user?.full_name)}
              </span>
              <span className="profile-meta">
                <div className="profile-name">{user?.full_name || "Authenticated User"}</div>
                <div className="profile-email">{user?.email || ""}</div>
              </span>
              <ChevronDown size={15} style={{ color: "var(--color-text-secondary)" }} />
            </button>

            {menuOpen && (
              <div className="profile-dropdown" role="menu">
                <NavLink
                  to="/profile"
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => setMenuOpen(false)}
                >
                  <UserCircle size={15} />
                  <span>Account Profile</span>
                </NavLink>
                <div className="dropdown-divider" />
                <button
                  type="button"
                  className="dropdown-item"
                  role="menuitem"
                  onClick={handleLogout}
                  style={{ color: "var(--color-error)" }}
                >
                  <LogOut size={15} />
                  <span>Sign Out</span>
                </button>
              </div>
            )}
          </div>
        </header>

        <main className="page-content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
