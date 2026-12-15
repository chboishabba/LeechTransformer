# KWin counter permission handoff

When direct fdinfo access is refused, the existing display owner can read
only the invoking user's actual system KWin DRM gfx counters via a fixed sudo
helper. No group/capability, ptrace, sudoers, lease or display-service change.
Review the helper before installing from the pinned checkout.

    python3 -m unittest discover -s tests -p 'test_x369_*display*py' -v
    python3 -m unittest discover -s tests -p 'test_x369_kwin_fdinfo_helper.py' -v
    sudo install -d -o root -g root -m 0755 /usr/local/libexec
    sudo install -o root -g root -m 0755 scripts/x369_kwin_fdinfo_helper.py /usr/local/libexec/x369-kwin-fdinfo
    sudo -v

Run the workload as the normal operator, never with sudo. Existing sudo
authorization and a valid terminal timestamp are required; expiry refuses
observation. No passwordless grant or broad capability. Missing engine
counters still refuse. Tests are CPU fixtures, not physical evidence.
