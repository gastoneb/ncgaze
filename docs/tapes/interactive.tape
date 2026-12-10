# Interactive map: zoom in, step through days, jump to a date, free the scale, switch variable.
Output docs/media/interactive.gif
Set Height 760
Source docs/tapes/_settings.tape

Type "ncgaze demo.nc tas -i"
Sleep 400ms
Enter
Sleep 1.5s
Type@600ms "++wwww"
Sleep 600ms
Type@400ms "]]]]]]]]"
Sleep 800ms
Type "g"
Sleep 300ms
Type@90ms "2023-07-15"
Sleep 400ms
Enter
Sleep 1.2s
Type "f"
Sleep 1.5s
Type@400ms "]]]]"
Sleep 800ms
Type "v"
Sleep 400ms
Type@120ms "elev"
Sleep 500ms
Enter
Sleep 1.5s
Type@700ms "--"
Sleep 2s
Type "q"
Sleep 300ms
