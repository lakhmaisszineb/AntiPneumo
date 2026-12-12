export type BadgeStatus = 'online' | 'offline' | 'unknown' | 'not_verified' | 'loaded' | 'missing'
export default function StatusBadge({ status, label }: { status: BadgeStatus; label: string }) {
  return <span className={`status-badge ${status}`}><span className="status-dot"/> {label}</span>
}
