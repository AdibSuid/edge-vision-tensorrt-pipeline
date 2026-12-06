#!/usr/bin/env bash
# Put the Jetson Orin Nano Super into MAXN SUPER power mode and lock clocks to max.
#
# Usage:
#   sudo ./scripts/enable_super_mode.sh            # enable MAXN SUPER + jetson_clocks
#   sudo ./scripts/enable_super_mode.sh --fan      # ...and force fan to max
#   sudo ./scripts/enable_super_mode.sh --restore  # restore clocks saved before locking
#   ./scripts/enable_super_mode.sh --status        # show current mode/clocks (no sudo)
#
# The MAXN_SUPER mode ID is resolved by NAME from /etc/nvpmodel.conf instead of
# being hard-coded, because IDs differ between JetPack releases/modules.
set -euo pipefail

NVP_CONF="/etc/nvpmodel.conf"
MODE_NAME="${MODE_NAME:-MAXN_SUPER}"
CLOCKS_BACKUP="/var/tmp/jetson_clocks_pre_super.conf"

log()  { printf '[super-mode] %s\n' "$*"; }
die()  { printf '[super-mode] ERROR: %s\n' "$*" >&2; exit 1; }

status() {
    nvpmodel -q 2>/dev/null | sed 's/^/  /' || true
    if [[ $EUID -eq 0 ]]; then jetson_clocks --show 2>/dev/null | head -n 12 | sed 's/^/  /'; fi
}

require_root() { [[ $EUID -eq 0 ]] || die "run with sudo"; }

resolve_mode_id() {
    [[ -r "$NVP_CONF" ]] || die "$NVP_CONF not found (is this a Jetson?)"
    local id
    id=$(grep -E "^<\s*POWER_MODEL\s+ID=[0-9]+\s+NAME=${MODE_NAME}\s*>" "$NVP_CONF" \
         | sed -E 's/.*ID=([0-9]+).*/\1/' | head -n1)
    [[ -n "$id" ]] || die "power mode '$MODE_NAME' not in $NVP_CONF. Available: $(grep -oE 'NAME=[A-Za-z0-9_]+' "$NVP_CONF" | cut -d= -f2 | tr '\n' ' ')
       -> MAXN_SUPER requires JetPack 6.2+ (L4T R36.4.3+)."
    echo "$id"
}

FAN=0
case "${1:-}" in
    --status)  status; exit 0 ;;
    --restore)
        require_root
        [[ -f "$CLOCKS_BACKUP" ]] || die "no backup at $CLOCKS_BACKUP"
        jetson_clocks --restore "$CLOCKS_BACKUP"
        log "clocks restored from $CLOCKS_BACKUP"; exit 0 ;;
    --fan)     FAN=1 ;;
    "")        ;;
    *)         die "unknown option: $1" ;;
esac

require_root
MODE_ID=$(resolve_mode_id)
CURRENT=$(nvpmodel -q 2>/dev/null | grep -oE 'NV Power Mode: \S+' | awk '{print $4}' || true)

if [[ "$CURRENT" == "$MODE_NAME" ]]; then
    log "already in $MODE_NAME (ID $MODE_ID)"
else
    log "switching power mode: ${CURRENT:-unknown} -> $MODE_NAME (ID $MODE_ID)"
    # Some transitions ask "reboot required? (YES/NO)"; answer NO non-interactively
    # and tell the user, rather than rebooting a remote box unexpectedly.
    if ! echo "NO" | nvpmodel -m "$MODE_ID"; then
        die "nvpmodel -m $MODE_ID failed"
    fi
    NEW=$(nvpmodel -q 2>/dev/null | grep -oE 'NV Power Mode: \S+' | awk '{print $4}' || true)
    [[ "$NEW" == "$MODE_NAME" ]] || log "WARNING: mode reads '$NEW' - a reboot may be required to apply $MODE_NAME"
fi

if [[ ! -f "$CLOCKS_BACKUP" ]]; then
    jetson_clocks --store "$CLOCKS_BACKUP"
    log "saved pre-lock clock state to $CLOCKS_BACKUP"
fi

if [[ $FAN -eq 1 ]]; then jetson_clocks --fan; else jetson_clocks; fi
log "jetson_clocks applied (CPU/GPU/EMC locked at max for $MODE_NAME)"
status
