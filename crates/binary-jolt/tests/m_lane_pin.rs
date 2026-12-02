//! With `MAGNETAR_M_LANE_PIN=1` the M lane's workers stay inside the affinity mask the process started with
//! (`runtime::workers`): run under `taskset -c` to check a subset of the CPUs. A binary of its own: the variable is read
//! once, when the pool is first built.
#![cfg(target_os = "linux")]

use binary_jolt::runtime::workers;

/// The CPUs in the calling thread's affinity mask, ascending.
fn mask() -> Vec<usize> {
    // SAFETY: a zeroed cpu_set_t is the empty set; sched_getaffinity(0, ..) writes the calling thread's mask into it,
    // within the size given, and CPU_ISSET reads it for CPUs below CPU_SETSIZE.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        assert_eq!(libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set), 0, "sched_getaffinity");
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

#[test]
fn pinned_lane_workers_stay_inside_the_affinity_mask() {
    std::env::set_var("MAGNETAR_M_LANE_PIN", "1");
    let inherited = mask();
    let lane = workers::m_lane().expect("the M lane's pool");
    let masks: Vec<Vec<usize>> = lane.broadcast(|_| mask());
    eprintln!("inherited mask {inherited:?}");
    eprintln!("{} lane workers' masks {masks:?}", masks.len());
    assert_eq!(masks.len(), lane.current_num_threads());
    for m in &masks {
        assert!(!m.is_empty() && m.iter().all(|c| inherited.contains(c)), "a lane worker's mask {m:?} leaves {inherited:?}");
    }
}
