use nalgebra::SMatrix;
use crate::tracker::rect::Xyah;

pub type DetectBox = Xyah<f32>;
pub type StateMean = SMatrix<f32, 1, 8>;
pub type StateCov = SMatrix<f32, 8, 8>;
pub type StateHMean = SMatrix<f32, 1, 4>;
pub type StateHCov = SMatrix<f32, 4, 4>;

#[derive(Debug, Clone, Copy)]
pub struct KalmanFilter {
    std_weight_position: f32,
    std_weight_velocity: f32,
    motion_mat: SMatrix<f32, 8, 8>,
    update_mat: SMatrix<f32, 4, 8>
}

impl KalmanFilter {
    pub fn new(std_weight_position: f32, std_weight_velocity: f32) -> Self {
        const N_DIM: usize = 4;
        const DT: f32 = 1.0;

        let mut motion_mat = SMatrix::<f32, 8, 8>::identity();
        for i in 0..N_DIM {
            motion_mat[(i, i + N_DIM)] = DT;
        }
        let update_mat = SMatrix::<f32, 4, 8>::identity();
        Self {
            std_weight_position,
            std_weight_velocity,
            motion_mat,
            update_mat
        }
    }

    pub fn initiate(&self, measurement: &DetectBox) -> (StateMean, StateCov) {
        let mut mean = StateMean::zeros();
        mean.fixed_view_mut::<1, 4>(0, 0).copy_from(measurement);

        let std = StateMean::from_column_slice(&[
            2.0f32 * self.std_weight_position * measurement[3],
            2.0f32 * self.std_weight_position * measurement[3],
            1e-2f32,
            2.0f32 * self.std_weight_position * measurement[3],
            10.0f32 * self.std_weight_velocity * measurement[3],
            10.0f32 * self.std_weight_velocity * measurement[3],
            1e-5f32,
            10.0f32 * self.std_weight_velocity * measurement[3]
        ]);

        let squared = std.map( |x| x * x);
        let cov = StateCov::from_diagonal(&squared.transpose()); 

        (mean, cov)
    }

    pub fn predict(&self, mean: &StateMean, cov: &StateCov) -> (StateMean, StateCov) {
        let std = StateMean::from_column_slice(&[
            self.std_weight_position * mean[3],
            self.std_weight_position * mean[3],
            1e-2f32,
            self.std_weight_position * mean[3],
            self.std_weight_velocity * mean[3],
            self.std_weight_velocity * mean[3],
            1e-5f32,
            self.std_weight_velocity * mean[3]
        ]);

        let square = std.map( |x| x * x);
        let motion_cov = StateCov::from_diagonal(&square.transpose());

        let predicted_mean = self.motion_mat * mean.transpose();
        let predicted_cov = self.motion_mat * cov * self.motion_mat.transpose() + motion_cov;

        (predicted_mean.transpose(), predicted_cov)
    }

    pub fn update(&self, mean: &StateMean, cov: &StateCov, measurement: & DetectBox) -> (StateMean, StateCov) {
        let (projected_mean, projected_cov) = self.project(mean, cov);

        let b = (cov * self.update_mat.transpose()).transpose();
        let kalman_gain = projected_cov.cholesky().expect("Cholesky decomposition failed").solve(&b).transpose();
        let innovation = measurement - projected_mean;

        let tmp = innovation * kalman_gain.transpose();
        let updated_mean = mean + tmp;
        let updated_cov = cov - kalman_gain * projected_cov * kalman_gain.transpose();

        (updated_mean, updated_cov)
    }

    fn project(&self, mean: &StateMean, cov: &StateCov) -> (StateHMean, StateHCov) {
        let std = DetectBox::from_column_slice(&[
            self.std_weight_position * mean[3],
            self.std_weight_position * mean[3],
            1e-1f32,
            self.std_weight_position * mean[3]
        ]);

        let projected_mean = self.update_mat * mean.transpose();
        let mut projected_cov = self.update_mat * cov * self.update_mat.transpose();
        projected_cov += StateHCov::from_diagonal(&std.map( |x| x * x).transpose());

        (projected_mean.transpose(), projected_cov)
    }
}