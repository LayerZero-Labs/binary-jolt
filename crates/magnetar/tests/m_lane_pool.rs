//! The lanes' pool honours `MAGNETAR_M_LANE_THREADS` (specs/binary-jolt/jolt/J13-fs.md J13.2; `runtime::workers`):
//! the M lane and the Trees M lane both run on it. A binary of its own: the variable is read once, when the pool is
//! first built.

use magnetar::runtime::workers;

#[test]
fn the_lane_pool_honours_its_thread_count() {
    std::env::set_var("MAGNETAR_M_LANE_THREADS", "3");
    assert_eq!(workers::m_lane_threads(), Some(3));
    let lane = workers::m_lane().expect("the M lane's pool");
    assert_eq!(lane.current_num_threads(), 3);
    let names: Vec<String> = lane.broadcast(|_| std::thread::current().name().unwrap_or_default().to_string());
    assert_eq!(names.len(), 3);
    assert!(names.iter().all(|n| n.starts_with("magnetar-m-lane-")), "{names:?}");
}
