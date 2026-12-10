# Interactive map: the jet stream day by day, zoom in, then switch to the moisture in the air.
Output docs/media/interactive.gif
Set Height 760
Source docs/tapes/_settings.tape

Type "ncgaze weather.nc jet -i"
Sleep 400ms
Enter
Sleep 1.5s
Type@300ms "]]]]]]"
Sleep 600ms
Type@500ms "+wwd+"
Sleep 500ms
Type@350ms "]]]]"
Sleep 800ms
Type "v"
Sleep 400ms
Type@100ms "pwat"
Sleep 400ms
Enter
Sleep 1.2s
Type@350ms "]]]]]]]]"
Sleep 2.5s
Hide
Type "q"
