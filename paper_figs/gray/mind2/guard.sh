K=$HOME/tmp/kss/ln; ID=knorm2sigma3inv001gfbgray; P=$K/yoked/$ID.pipeline.log
PID=$(pgrep -f "^bash $K/yoked/yk_$ID.sh m2")
until grep -qE "m2 aff record exit" $P; do tmux has-session -t gray_former 2>/dev/null || exit 0; sleep 2; done
tmux has-session -t gray_former 2>/dev/null || exit 0
kill -STOP $PID; echo "$(date '+%F %T') guard: pipeline held until early former ends" >> $P
while tmux has-session -t gray_former 2>/dev/null; do sleep 20; done
kill -CONT $PID; echo "$(date '+%F %T') guard: pipeline released" >> $P
