#!/usr/bin/env bash
# Does everything in a Mac app run on the oldest macOS the app says it needs?
#
#   ./scripts/check-mac-version.sh /Applications/Manifold.app
#
# Info.plist makes the promise (LSMinimumSystemVersion). Each program and
# library names the macOS it was built for, and one built for a newer macOS
# may use what an older one does not have. v0.3.2 promised 12.0 and had 68
# files built for 15.0, because the build took whichever Python it found.
set -euo pipefail
app="$1"
promised="$(plutil -extract LSMinimumSystemVersion raw "$app/Contents/Info.plist")"
looked=0
newer=0
while IFS= read -r -d '' file; do
    # LC_BUILD_VERSION says "minos", its predecessor said "version". Nothing
    # at all is printed for a file that is not a program.
    built_for="$(otool -l "$file" 2>/dev/null | awk '
        $2 == "LC_BUILD_VERSION" || $2 == "LC_VERSION_MIN_MACOSX" { found = 1 }
        found && ($1 == "minos" || $1 == "version") { print $2; exit }')"
    [ -n "$built_for" ] || continue
    looked=$((looked + 1))
    newest="$(printf '%s\n%s\n' "$built_for" "$promised" | sort -V | tail -1)"
    if [ "$newest" != "$promised" ]; then
        echo "built for macOS $built_for: ${file#"$app"/}" >&2
        newer=$((newer + 1))
    fi
done < <(find "$app/Contents" -type f \( -perm -u+x -o -name '*.dylib' -o -name '*.so' \) -print0)
# None found means that the check is broken, not that the app is fine.
[ "$looked" -gt 0 ] || { echo "found no program in $app" >&2; exit 1; }
echo "$looked programs and libraries, $newer built for a newer macOS than $promised"
[ "$newer" -eq 0 ]
